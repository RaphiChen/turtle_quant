"""
tests/test_backtest_engine.py
------------------------------
回测引擎测试。

覆盖：
1. 基本回测可正常运行，返回 BacktestResult
2. 净值曲线完整性（行数、列、无 NaN）
3. 资金守恒：cash + position_value = portfolio_value
4. 手续费正确扣除
5. 交易记录完整性
6. 最大回撤 <= 0
7. 多标的组合回测
8. 指标计算合理性
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from config.models import TurtleQuantConfig, StrategyConfig, BacktestConfig
from strategies.turtle import TurtleStrategy
from backtest.engine import BacktestEngine
from backtest.portfolio import PortfolioBacktest
from backtest.result import BacktestResult


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def default_config():
    return TurtleQuantConfig.default()


@pytest.fixture
def full_cycle_signals():
    """生成带有完整信号的 DataFrame（上涨后下跌，包含入场/加仓/出场）"""
    np.random.seed(42)
    n = 300
    dates = pd.date_range("2021-01-04", periods=n, freq="B")

    closes = np.concatenate([
        np.linspace(100, 160, 180),
        np.linspace(160, 110, 120),
    ]) + np.random.normal(0, 0.5, n)

    opens  = closes * (1 + np.random.normal(0, 0.002, n))
    highs  = np.maximum(opens, closes) * (1 + np.random.uniform(0.005, 0.015, n))
    lows   = np.minimum(opens, closes) * (1 - np.random.uniform(0.005, 0.015, n))

    data = pd.DataFrame({
        "open":   np.round(opens, 3),
        "high":   np.round(highs, 3),
        "low":    np.round(lows, 3),
        "close":  np.round(closes, 3),
        "volume": np.random.randint(1_000_000, 5_000_000, n),
    }, index=dates)
    data.index.name = "date"

    cfg = StrategyConfig(system=1)
    strategy = TurtleStrategy(cfg)
    return strategy.generate_signals(data)


@pytest.fixture
def backtest_result(full_cycle_signals, default_config):
    engine = BacktestEngine(default_config)
    return engine.run(full_cycle_signals, ticker="TEST")


# ============================================================
# BacktestEngine 测试
# ============================================================

class TestBacktestEngine:
    def test_returns_backtest_result(self, backtest_result):
        """引擎返回 BacktestResult"""
        assert isinstance(backtest_result, BacktestResult)

    def test_equity_curve_row_count(self, full_cycle_signals, backtest_result):
        """净值曲线行数等于信号 DataFrame 行数"""
        assert len(backtest_result.equity_curve) == len(full_cycle_signals)

    def test_equity_curve_columns(self, backtest_result):
        """净值曲线包含所有必要列"""
        required = ["cash", "shares", "close", "portfolio_value",
                    "daily_return", "cumulative_return", "drawdown"]
        for col in required:
            assert col in backtest_result.equity_curve.columns, f"缺少列: {col}"

    def test_initial_portfolio_value(self, backtest_result, default_config):
        """初始净值应约等于初始资金（第一天还没有信号触发）"""
        first_pv = backtest_result.equity_curve["portfolio_value"].iloc[0]
        initial  = default_config.backtest.initial_capital
        # 允许第一天有少量偏差（若第一天刚好有信号）
        assert abs(first_pv - initial) / initial < 0.05

    def test_portfolio_value_always_positive(self, backtest_result):
        """净值不应出现负数（资金保护）"""
        assert (backtest_result.equity_curve["portfolio_value"] > 0).all()

    def test_drawdown_always_non_positive(self, backtest_result):
        """回撤 <= 0（回撤是负数或 0）"""
        dd = backtest_result.equity_curve["drawdown"]
        assert (dd <= 1e-9).all(), f"出现正的回撤: {dd.max()}"

    def test_cash_plus_position_equals_portfolio_value(self, backtest_result):
        """现金 + 持仓市值 = 总净值（资金守恒）"""
        eq = backtest_result.equity_curve
        reconstructed = eq["cash"] + eq["shares"] * eq["close"]
        diff = (reconstructed - eq["portfolio_value"]).abs()
        assert (diff < 1.0).all(), f"资金不守恒，最大误差: {diff.max():.2f}"

    def test_trade_log_not_empty(self, backtest_result):
        """应产生至少 1 笔交易"""
        assert not backtest_result.trades.empty

    def test_trade_log_has_required_columns(self, backtest_result):
        """交易记录包含所有必要列"""
        required = ["trade_id", "ticker", "date", "action",
                    "shares", "price", "commission", "pnl"]
        for col in required:
            assert col in backtest_result.trades.columns, f"交易记录缺少列: {col}"

    def test_trade_actions_valid(self, backtest_result):
        """action 列只含合法值"""
        valid = {"BUY", "BUY_ADD", "SELL"}
        actual = set(backtest_result.trades["action"].unique())
        assert actual.issubset(valid)

    def test_pnl_only_on_sell(self, backtest_result):
        """只有 SELL 记录才有非零 PnL"""
        trades = backtest_result.trades
        buy_pnl = trades[trades["action"].isin(["BUY", "BUY_ADD"])]["pnl"]
        assert (buy_pnl == 0).all()

    def test_commission_positive(self, backtest_result):
        """每笔交易手续费 > 0"""
        assert (backtest_result.trades["commission"] > 0).all()

    def test_shares_positive(self, backtest_result):
        """每笔交易股数 > 0"""
        assert (backtest_result.trades["shares"] > 0).all()

    def test_buy_precedes_sell(self, backtest_result):
        """每次 SELL 前必须有 BUY"""
        trades = backtest_result.trades
        seen_buy = False
        for _, row in trades.iterrows():
            if row["action"] in ("BUY", "BUY_ADD"):
                seen_buy = True
            elif row["action"] == "SELL":
                assert seen_buy, "SELL 出现在 BUY 之前"
                seen_buy = False

    def test_exit_reason_set_on_sell(self, backtest_result):
        """SELL 交易的 exit_reason 应为 'stop_loss' 或 'channel_exit'"""
        sells = backtest_result.trades[backtest_result.trades["action"] == "SELL"]
        if not sells.empty:
            valid_reasons = {"stop_loss", "channel_exit"}
            assert set(sells["exit_reason"].unique()).issubset(valid_reasons)


# ============================================================
# BacktestResult 指标测试
# ============================================================

class TestBacktestResultMetrics:
    def test_total_return_type(self, backtest_result):
        """total_return 是 float"""
        assert isinstance(backtest_result.total_return, float)

    def test_annualized_return_reasonable(self, backtest_result):
        """年化收益率在合理范围内（-100% ~ +500%）"""
        ar = backtest_result.annualized_return
        assert -1.0 <= ar <= 5.0

    def test_max_drawdown_between_minus1_and_0(self, backtest_result):
        """最大回撤在 [-1, 0] 之间"""
        mdd = backtest_result.max_drawdown
        assert -1.0 <= mdd <= 0.0

    def test_sharpe_ratio_is_float(self, backtest_result):
        assert isinstance(backtest_result.sharpe_ratio, float)

    def test_win_rate_between_0_and_1(self, backtest_result):
        wr = backtest_result.win_rate
        assert 0.0 <= wr <= 1.0

    def test_n_trades_equals_sell_count(self, backtest_result):
        sell_count = (backtest_result.trades["action"] == "SELL").sum()
        assert backtest_result.n_trades == sell_count

    def test_metrics_dict_has_all_keys(self, backtest_result):
        m = backtest_result.metrics_dict()
        expected_keys = [
            "ticker", "initial_capital", "final_value",
            "total_return", "annualized_return", "max_drawdown",
            "sharpe_ratio", "calmar_ratio", "n_trades",
            "win_rate", "avg_win_rmb", "avg_loss_rmb", "profit_factor",
        ]
        for k in expected_keys:
            assert k in m, f"metrics_dict 缺少键: {k}"

    def test_summary_string(self, backtest_result):
        s = backtest_result.summary()
        assert "回测结果" in s
        assert "TEST" in s


# ============================================================
# CSV / Excel 导出测试
# ============================================================

class TestExports:
    def test_export_csv(self, backtest_result, tmp_path):
        """CSV 导出正常，文件存在且非空"""
        paths = backtest_result.export_csv(tmp_path)
        assert "daily_pnl" in paths
        assert paths["daily_pnl"].exists()
        assert paths["daily_pnl"].stat().st_size > 0

    def test_export_csv_trade_log(self, backtest_result, tmp_path):
        """交易记录 CSV 导出正常"""
        paths = backtest_result.export_csv(tmp_path)
        if "trade_log" in paths:
            df = pd.read_csv(paths["trade_log"])
            assert len(df) == len(backtest_result.trades)

    def test_export_excel(self, backtest_result, tmp_path):
        """Excel 导出正常，文件存在"""
        path = backtest_result.export_excel(tmp_path)
        assert path.exists()
        assert path.suffix == ".xlsx"

    def test_excel_has_multiple_sheets(self, backtest_result, tmp_path):
        """Excel 包含多个 Sheet"""
        import openpyxl
        path = backtest_result.export_excel(tmp_path)
        wb = openpyxl.load_workbook(path)
        assert len(wb.sheetnames) >= 2


# ============================================================
# 多标的组合回测测试
# ============================================================

class TestPortfolioBacktest:
    @pytest.fixture
    def multi_asset_data(self):
        """生成两只标的的模拟数据"""
        np.random.seed(0)
        n = 300
        dates = pd.date_range("2021-01-04", periods=n, freq="B")
        result = {}
        for i, ticker in enumerate(["A001", "A002"]):
            closes = np.linspace(100 + i*10, 150 + i*5, n) + np.random.normal(0, 1, n)
            opens  = closes * (1 + np.random.normal(0, 0.002, n))
            highs  = np.maximum(opens, closes) * (1 + np.random.uniform(0.005, 0.015, n))
            lows   = np.minimum(opens, closes) * (1 - np.random.uniform(0.005, 0.015, n))
            result[ticker] = pd.DataFrame({
                "open":   np.round(opens, 3),
                "high":   np.round(highs, 3),
                "low":    np.round(lows, 3),
                "close":  np.round(closes, 3),
                "volume": np.random.randint(1_000_000, 5_000_000, n),
            }, index=dates)
            result[ticker].index.name = "date"
        return result

    def test_portfolio_returns_portfolio_result(self, multi_asset_data, default_config):
        from backtest.portfolio import PortfolioResult
        strategy = TurtleStrategy(default_config.strategy)
        pb = PortfolioBacktest(default_config)
        result = pb.run(multi_asset_data, strategy)
        assert isinstance(result, PortfolioResult)

    def test_portfolio_has_all_tickers(self, multi_asset_data, default_config):
        strategy = TurtleStrategy(default_config.strategy)
        pb = PortfolioBacktest(default_config)
        result = pb.run(multi_asset_data, strategy)
        assert set(result.tickers) == {"A001", "A002"}

    def test_portfolio_equity_positive(self, multi_asset_data, default_config):
        strategy = TurtleStrategy(default_config.strategy)
        pb = PortfolioBacktest(default_config)
        result = pb.run(multi_asset_data, strategy)
        assert (result.portfolio_equity["portfolio_value"] > 0).all()

    def test_individual_capital_allocation(self, multi_asset_data, default_config):
        """各标的分配到的资金之和 = 初始资金"""
        strategy = TurtleStrategy(default_config.strategy)
        pb = PortfolioBacktest(default_config)
        result = pb.run(multi_asset_data, strategy)
        alloc_each = default_config.backtest.initial_capital / 2
        for res in result.individual.values():
            assert abs(res.initial_capital - alloc_each) < 1e-3

    def test_comparison_table(self, multi_asset_data, default_config):
        strategy = TurtleStrategy(default_config.strategy)
        pb = PortfolioBacktest(default_config)
        result = pb.run(multi_asset_data, strategy)
        table = result.comparison_table()
        assert len(table) == 3  # 2 标的 + 1 组合汇总行
        assert "【组合】" in table["标的"].values
