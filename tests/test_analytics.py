"""
tests/test_analytics.py
------------------------
分析层 & AI 报告模块测试。
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from config.models import TurtleQuantConfig
from strategies.turtle import TurtleStrategy
from backtest.engine import BacktestEngine
from backtest.result import BacktestResult
from analytics.metrics import (
    compute_extended_metrics, metrics_to_report_string,
    _max_consecutive, _compute_monthly_returns,
)
from analytics.visualizer import Visualizer
from analytics.comparator import compare_metrics_table, compare_equity_curves


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="module")
def backtest_result():
    """模块级 fixture，避免重复运行回测"""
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
        "open": np.round(opens, 3), "high": np.round(highs, 3),
        "low": np.round(lows, 3),  "close": np.round(closes, 3),
        "volume": np.random.randint(1_000_000, 5_000_000, n),
    }, index=dates)
    data.index.name = "date"

    cfg = TurtleQuantConfig.default()
    strategy = TurtleStrategy(cfg.strategy)
    signals  = strategy.generate_signals(data)
    engine   = BacktestEngine(cfg)
    return engine.run(signals, ticker="TESTX")


# ============================================================
# 指标计算测试
# ============================================================

class TestExtendedMetrics:
    def test_returns_dict(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        assert isinstance(m, dict)

    def test_has_sortino(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        assert "sortino_ratio" in m
        assert isinstance(m["sortino_ratio"], float)

    def test_has_var_cvar(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        assert "var_95_pct" in m
        assert "cvar_95_pct" in m

    def test_cvar_lte_var(self, backtest_result):
        """CVaR（尾部均值）应 <= VaR（因为都是负数，CVaR 更负）"""
        m = compute_extended_metrics(backtest_result)
        if m["var_95_pct"] is not None and m["cvar_95_pct"] is not None:
            assert m["cvar_95_pct"] <= m["var_95_pct"], \
                "CVaR 应 <= VaR（损失更大）"

    def test_recovery_factor(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        assert "recovery_factor" in m

    def test_monthly_returns_is_series(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        assert isinstance(m["monthly_returns"], pd.Series)
        assert len(m["monthly_returns"]) > 0

    def test_max_consec_losses(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        assert "max_consec_losses" in m
        assert m["max_consec_losses"] >= 0

    def test_avg_holding_days_positive(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        hd = m["avg_holding_days"]
        if hd is not None:
            assert hd > 0

    def test_total_commission_positive(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        assert m["total_commission_rmb"] >= 0

    def test_metrics_string_not_empty(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        s = metrics_to_report_string(m)
        assert len(s) > 100
        assert "TESTX" in s


class TestMaxConsecutive:
    def test_basic(self):
        assert _max_consecutive(np.array([1,0,0,0,1,1]), value=0) == 3
        assert _max_consecutive(np.array([1,1,1,0,1]), value=1) == 3

    def test_empty(self):
        assert _max_consecutive(np.array([]), value=0) == 0

    def test_all_same(self):
        assert _max_consecutive(np.array([0,0,0,0]), value=0) == 4


class TestMonthlyReturns:
    def test_monthly_returns_period_index(self, backtest_result):
        m = compute_extended_metrics(backtest_result)
        monthly = m["monthly_returns"]
        # Period index
        assert hasattr(monthly.index, "freq") or hasattr(monthly.index[0], "month")

    def test_monthly_returns_reasonable(self, backtest_result):
        """月度收益率应在合理范围内（-50% ~ +50%）"""
        m = compute_extended_metrics(backtest_result)
        monthly = m["monthly_returns"]
        assert (monthly.abs() < 0.5).all(), f"月收益率异常: {monthly[monthly.abs() >= 0.5]}"


# ============================================================
# 可视化测试（不测试图表内容，只测试能否正常生成）
# ============================================================

class TestVisualizer:
    def test_equity_curve_returns_figure(self, backtest_result, tmp_path):
        import matplotlib.pyplot as plt
        matplotlib = pytest.importorskip("matplotlib")
        viz = Visualizer(backtest_result)
        fig = viz.plot_equity_curve(save_path=tmp_path / "eq.png")
        assert fig is not None
        plt.close("all")

    def test_drawdown_returns_figure(self, backtest_result, tmp_path):
        import matplotlib.pyplot as plt
        viz = Visualizer(backtest_result)
        fig = viz.plot_drawdown(save_path=tmp_path / "dd.png")
        assert fig is not None
        plt.close("all")

    def test_monthly_heatmap_returns_figure(self, backtest_result, tmp_path):
        import matplotlib.pyplot as plt
        viz = Visualizer(backtest_result)
        fig = viz.plot_monthly_heatmap(save_path=tmp_path / "hm.png")
        assert fig is not None
        plt.close("all")

    def test_trade_distribution_returns_figure(self, backtest_result, tmp_path):
        import matplotlib.pyplot as plt
        viz = Visualizer(backtest_result)
        fig = viz.plot_trade_distribution(save_path=tmp_path / "td.png")
        assert fig is not None
        plt.close("all")

    def test_dashboard_returns_figure(self, backtest_result, tmp_path):
        import matplotlib.pyplot as plt
        viz = Visualizer(backtest_result)
        fig = viz.plot_dashboard(save_path=tmp_path / "dashboard.png")
        assert fig is not None
        plt.close("all")

    def test_dashboard_file_created(self, backtest_result, tmp_path):
        import matplotlib.pyplot as plt
        viz = Visualizer(backtest_result)
        save_path = tmp_path / "test_dashboard.png"
        viz.plot_dashboard(save_path=save_path)
        plt.close("all")
        assert save_path.exists()
        assert save_path.stat().st_size > 10_000   # > 10KB，说明图有内容

    def test_save_all(self, backtest_result, tmp_path):
        import matplotlib.pyplot as plt
        viz = Visualizer(backtest_result)
        paths = viz.save_all(output_dir=tmp_path)
        plt.close("all")
        assert len(paths) == 5
        for name, path in paths.items():
            assert path.exists(), f"{name} 文件未生成"


# ============================================================
# 对比器测试
# ============================================================

class TestComparator:
    @pytest.fixture
    def two_results(self, backtest_result):
        """生成第二个回测结果用于对比"""
        np.random.seed(7)
        n = 300
        dates = pd.date_range("2021-01-04", periods=n, freq="B")
        closes = np.linspace(50, 80, n) + np.random.normal(0, 1, n)
        opens  = closes * (1 + np.random.normal(0, 0.002, n))
        highs  = np.maximum(opens, closes) * (1 + np.random.uniform(0.005, 0.015, n))
        lows   = np.minimum(opens, closes) * (1 - np.random.uniform(0.005, 0.015, n))

        data = pd.DataFrame({
            "open": np.round(opens, 3), "high": np.round(highs, 3),
            "low": np.round(lows, 3),  "close": np.round(closes, 3),
            "volume": np.random.randint(1_000_000, 5_000_000, n),
        }, index=dates)
        data.index.name = "date"

        cfg = TurtleQuantConfig.default()
        strategy = TurtleStrategy(cfg.strategy)
        signals  = strategy.generate_signals(data)
        engine   = BacktestEngine(cfg)
        result2  = engine.run(signals, ticker="TESTY")
        return [backtest_result, result2]

    def test_comparison_table(self, two_results):
        table = compare_metrics_table(two_results)
        assert len(table) == 2
        assert "标的" in table.columns
        assert "夏普比率" in table.columns

    def test_compare_equity_curves(self, two_results, tmp_path):
        import matplotlib.pyplot as plt
        fig = compare_equity_curves(two_results, save_path=tmp_path / "compare.png")
        plt.close("all")
        assert (tmp_path / "compare.png").exists()


# ============================================================
# AI 报告测试（模板模式，不需要 API Key）
# ============================================================

class TestReportGenerator:
    def test_template_mode_generates_file(self, backtest_result, tmp_path):
        """模板模式（无 API Key）应正常生成报告"""
        from ai_reports.generator import ReportGenerator
        # 清除环境变量确保走模板路径
        import os
        original_key = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            gen = ReportGenerator()
            path = gen.generate(backtest_result, output_dir=tmp_path)
            assert path.exists()
            assert path.suffix == ".md"
            content = path.read_text(encoding="utf-8")
            assert "TESTX" in content
            assert "## 一、核心指标汇总" in content
        finally:
            if original_key:
                os.environ["ANTHROPIC_API_KEY"] = original_key

    def test_report_contains_key_metrics(self, backtest_result, tmp_path):
        """报告中应包含关键指标数据"""
        from ai_reports.generator import ReportGenerator
        import os
        original_key = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            gen = ReportGenerator()
            path = gen.generate(backtest_result, output_dir=tmp_path)
            content = path.read_text(encoding="utf-8")
            assert "夏普比率" in content
            assert "最大回撤" in content
            assert "胜率" in content
        finally:
            if original_key:
                os.environ["ANTHROPIC_API_KEY"] = original_key
