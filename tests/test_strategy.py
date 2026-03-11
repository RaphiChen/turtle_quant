"""
tests/test_strategy.py
-----------------------
海龟策略与技术指标测试。

测试覆盖：
1. 指标计算正确性（ATR、唐奇安通道）
2. 信号生成：能产生入场/加仓/出场信号
3. 状态机约束：止损、最大 Units、空仓等
4. Look-ahead bias 检查（通道已 shift）
5. 策略注册机制
"""

import pytest
import numpy as np
import pandas as pd

from strategies.indicators import true_range, atr_wilder, donchian_channel, add_indicators
from strategies.turtle import TurtleStrategy
from strategies.registry import StrategyRegistry
from config.models import StrategyConfig


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def trending_up_data():
    """
    设计一段明显上涨行情：
    前 30 天震荡建仓期，之后稳步上涨（触发 System 1 入场）。
    """
    np.random.seed(0)
    n = 150
    dates = pd.date_range("2022-01-03", periods=n, freq="B")

    # 价格序列：0~30 震荡，30~150 线性上涨
    closes = np.concatenate([
        np.full(30, 100.0) + np.random.normal(0, 0.3, 30),
        np.linspace(100, 130, 120) + np.random.normal(0, 0.3, 120),
    ])

    opens  = closes * (1 + np.random.normal(0, 0.002, n))
    highs  = np.maximum(opens, closes) * (1 + np.random.uniform(0.003, 0.008, n))
    lows   = np.minimum(opens, closes) * (1 - np.random.uniform(0.003, 0.008, n))
    volumes = np.random.randint(1_000_000, 5_000_000, n)

    df = pd.DataFrame({
        "open":   np.round(opens, 3),
        "high":   np.round(highs, 3),
        "low":    np.round(lows, 3),
        "close":  np.round(closes, 3),
        "volume": volumes,
    }, index=dates)
    df.index.name = "date"
    return df


@pytest.fixture
def full_cycle_data():
    """
    上涨后下跌的完整周期（触发入场、加仓、出场）。
    """
    np.random.seed(42)
    n = 300
    dates = pd.date_range("2021-01-04", periods=n, freq="B")

    closes = np.concatenate([
        np.linspace(100, 160, 180),   # 上涨，触发 20日突破入场
        np.linspace(160, 110, 120),   # 下跌，触发 10日低点出场
    ]) + np.random.normal(0, 0.5, n)

    opens  = closes * (1 + np.random.normal(0, 0.002, n))
    highs  = np.maximum(opens, closes) * (1 + np.random.uniform(0.005, 0.015, n))
    lows   = np.minimum(opens, closes) * (1 - np.random.uniform(0.005, 0.015, n))

    df = pd.DataFrame({
        "open":   np.round(opens, 3),
        "high":   np.round(highs, 3),
        "low":    np.round(lows, 3),
        "close":  np.round(closes, 3),
        "volume": np.random.randint(1_000_000, 5_000_000, n),
    }, index=dates)
    df.index.name = "date"
    return df


@pytest.fixture
def default_strategy():
    return TurtleStrategy(StrategyConfig(system=1))


# ============================================================
# 技术指标测试
# ============================================================

class TestTrueRange:
    def test_first_row_no_prev_close(self, trending_up_data):
        """第一行无昨日收盘，TR = High - Low"""
        tr = true_range(trending_up_data)
        df = trending_up_data
        expected = df["high"].iloc[0] - df["low"].iloc[0]
        assert abs(tr.iloc[0] - expected) < 1e-6

    def test_tr_always_positive(self, full_cycle_data):
        """TR 必须 >= 0"""
        tr = true_range(full_cycle_data)
        assert (tr >= 0).all()

    def test_tr_gte_high_minus_low(self, full_cycle_data):
        """TR >= High - Low（因为 TR 还包含跳空）"""
        tr = true_range(full_cycle_data)
        hl = full_cycle_data["high"] - full_cycle_data["low"]
        assert (tr >= hl - 1e-9).all()


class TestATR:
    def test_atr_nan_in_warmup(self, trending_up_data):
        """前 period-1 行应为 NaN（预热期）"""
        period = 20
        atr = atr_wilder(trending_up_data, period)
        assert atr.iloc[:period - 1].isna().all()

    def test_atr_valid_after_warmup(self, trending_up_data):
        """预热期后 ATR 应为正数"""
        period = 20
        atr = atr_wilder(trending_up_data, period)
        assert (atr.iloc[period:] > 0).all()

    def test_atr_positive(self, full_cycle_data):
        """ATR 全部为正（跳过 NaN）"""
        atr = atr_wilder(full_cycle_data)
        valid = atr.dropna()
        assert (valid > 0).all()

    def test_atr_smoothing(self):
        """
        验证 Wilder 平滑：ATR 不应剧烈跳变。
        相邻两日 ATR 差值 < 0.3 × ATR（平滑性验证）。
        """
        np.random.seed(1)
        dates = pd.date_range("2020-01-01", periods=200, freq="B")
        closes = 100 + np.cumsum(np.random.normal(0, 1, 200))
        highs = closes + np.abs(np.random.normal(1, 0.3, 200))
        lows = closes - np.abs(np.random.normal(1, 0.3, 200))
        df = pd.DataFrame({"high": highs, "low": lows, "close": closes}, index=dates)
        df.index.name = "date"

        atr = atr_wilder(df, 20).dropna()
        daily_change = atr.diff().abs().dropna()
        assert (daily_change < 0.3 * atr.iloc[1:]).all(), "ATR 变化过于剧烈，平滑性有问题"


class TestDonchianChannel:
    def test_upper_is_n_day_max_shifted(self, full_cycle_data):
        """upper channel = 20日最高价的 shift(1)"""
        upper, _ = donchian_channel(full_cycle_data, 20, shift=True)
        expected = full_cycle_data["high"].rolling(20).max().shift(1)
        pd.testing.assert_series_equal(upper, expected, check_names=False)

    def test_lower_is_n_day_min_shifted(self, full_cycle_data):
        """lower channel = 10日最低价的 shift(1)"""
        _, lower = donchian_channel(full_cycle_data, 10, shift=True)
        expected = full_cycle_data["low"].rolling(10).min().shift(1)
        pd.testing.assert_series_equal(lower, expected, check_names=False)

    def test_no_shift_not_shifted(self, full_cycle_data):
        """shift=False 时，结果不等于 shift(1) 的结果"""
        upper_shifted, _ = donchian_channel(full_cycle_data, 20, shift=True)
        upper_raw, _     = donchian_channel(full_cycle_data, 20, shift=False)
        assert not upper_shifted.equals(upper_raw)

    def test_upper_gte_lower(self, full_cycle_data):
        """上轨 >= 下轨（同周期时）"""
        upper, lower = donchian_channel(full_cycle_data, 20, shift=False)
        valid = ~(upper.isna() | lower.isna())
        assert (upper[valid] >= lower[valid]).all()


# ============================================================
# 海龟策略信号测试
# ============================================================

class TestTurtleStrategy:
    def test_generate_signals_returns_dataframe(self, default_strategy, full_cycle_data):
        """generate_signals 返回 DataFrame"""
        result = default_strategy.generate_signals(full_cycle_data)
        assert isinstance(result, pd.DataFrame)

    def test_required_columns_in_output(self, default_strategy, full_cycle_data):
        """输出包含所有必要列"""
        result = default_strategy.generate_signals(full_cycle_data)
        for col in ["atr", "entry_channel", "exit_channel", "signal", "units", "stop_price"]:
            assert col in result.columns, f"输出缺少列: {col}"

    def test_has_entry_signals(self, default_strategy, full_cycle_data):
        """应产生至少 1 个入场信号（signal == 1）"""
        result = default_strategy.generate_signals(full_cycle_data)
        entries = (result["signal"] == 1).sum()
        assert entries >= 1, f"没有产生入场信号（上涨行情应触发突破）"

    def test_has_exit_signals(self, default_strategy, full_cycle_data):
        """应产生至少 1 个出场信号（signal == -1）"""
        result = default_strategy.generate_signals(full_cycle_data)
        exits = (result["signal"] == -1).sum()
        assert exits >= 1, f"没有产生出场信号"

    def test_stop_price_nan_when_no_position(self, default_strategy, full_cycle_data):
        """空仓时 stop_price 应为 NaN"""
        result = default_strategy.generate_signals(full_cycle_data)
        no_position = result["units"] == 0
        assert result.loc[no_position, "stop_price"].isna().all()

    def test_stop_price_set_on_entry(self, default_strategy, full_cycle_data):
        """开仓后 stop_price 应为非 NaN 正数"""
        result = default_strategy.generate_signals(full_cycle_data)
        in_position = result["units"] > 0
        assert result.loc[in_position, "stop_price"].notna().all()
        assert (result.loc[in_position, "stop_price"] > 0).all()

    def test_units_never_exceed_max(self, default_strategy, full_cycle_data):
        """持仓 Units 不超过配置的最大值"""
        result = default_strategy.generate_signals(full_cycle_data)
        assert (result["units"] <= default_strategy.config.max_units).all()

    def test_units_always_non_negative(self, default_strategy, full_cycle_data):
        """Units 不为负数"""
        result = default_strategy.generate_signals(full_cycle_data)
        assert (result["units"] >= 0).all()

    def test_signal_values_valid(self, default_strategy, full_cycle_data):
        """signal 只能是 {-1, 0, 1, 2}"""
        result = default_strategy.generate_signals(full_cycle_data)
        valid_signals = {-1, 0, 1, 2}
        unique_signals = set(result["signal"].unique())
        assert unique_signals.issubset(valid_signals), f"出现无效信号值: {unique_signals - valid_signals}"

    def test_exit_follows_entry(self, default_strategy, full_cycle_data):
        """出场信号（-1）之前必须有入场信号（1）"""
        result = default_strategy.generate_signals(full_cycle_data)
        signals = result["signal"]

        has_entered = False
        for s in signals:
            if s == 1:
                has_entered = True
            elif s == -1:
                assert has_entered, "出场信号出现在入场信号之前"
                has_entered = False

    def test_add_unit_only_when_in_position(self, default_strategy, full_cycle_data):
        """加仓信号（2）只能在持仓时出现"""
        result = default_strategy.generate_signals(full_cycle_data)
        add_mask = result["signal"] == 2
        # 加仓时 units 应该 > 1
        if add_mask.any():
            assert (result.loc[add_mask, "units"] > 1).all()

    def test_stop_below_entry(self, default_strategy, full_cycle_data):
        """
        入场当日：止损价 < 入场收盘价（做多时止损在下方）。
        差值应约等于 stop_loss_atr × ATR。
        """
        result = default_strategy.generate_signals(full_cycle_data)
        entries = result[result["signal"] == 1]

        if entries.empty:
            pytest.skip("无入场信号，跳过止损位置测试")

        for idx, row in entries.iterrows():
            assert row["stop_price"] < row["close"], f"{idx}: 止损价不在收盘价下方"
            expected_stop = row["close"] - default_strategy.config.stop_loss_atr * row["atr"]
            assert abs(row["stop_price"] - expected_stop) < 1e-6

    def test_system2_longer_entry_period(self, full_cycle_data):
        """System 2 使用更长周期（55日），应比 System 1 产生更少信号"""
        cfg1 = StrategyConfig(system=1)
        cfg2 = StrategyConfig(system=2)
        s1 = TurtleStrategy(cfg1)
        s2 = TurtleStrategy(cfg2)

        r1 = s1.generate_signals(full_cycle_data)
        r2 = s2.generate_signals(full_cycle_data)

        entries_s1 = (r1["signal"] == 1).sum()
        entries_s2 = (r2["signal"] == 1).sum()

        assert entries_s2 <= entries_s1, (
            f"System 2 入场次数 ({entries_s2}) 应 <= System 1 ({entries_s1})"
        )

    def test_original_data_not_modified(self, default_strategy, full_cycle_data):
        """generate_signals 不修改原始 DataFrame"""
        original_cols = set(full_cycle_data.columns)
        original_values = full_cycle_data["close"].copy()

        default_strategy.generate_signals(full_cycle_data)

        assert set(full_cycle_data.columns) == original_cols, "原始 DataFrame 被修改"
        pd.testing.assert_series_equal(full_cycle_data["close"], original_values)


# ============================================================
# 策略注册机制测试
# ============================================================

class TestStrategyRegistry:
    def test_turtle_registered(self):
        """海龟策略应已注册"""
        assert "turtle" in StrategyRegistry.list_strategies()

    def test_get_turtle_strategy(self):
        """通过注册表获取海龟策略实例"""
        cfg = StrategyConfig()
        strategy = StrategyRegistry.get("turtle", cfg)
        assert isinstance(strategy, TurtleStrategy)

    def test_unknown_strategy_raises(self):
        """未知策略名应抛出 ValueError"""
        cfg = StrategyConfig()
        with pytest.raises(ValueError, match="未知策略"):
            StrategyRegistry.get("nonexistent_strategy_xyz", cfg)

    def test_strategy_describe(self):
        """describe() 应返回包含关键信息的字符串"""
        cfg = StrategyConfig(system=1)
        strategy = TurtleStrategy(cfg)
        desc = strategy.describe()
        assert "System 1" in desc
        assert "20" in desc  # entry period
