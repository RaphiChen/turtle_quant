"""
analytics/comparator.py
------------------------
多标的 / 多策略横向对比。

功能：
    compare_equity_curves()  — 多净值曲线叠加图
    compare_metrics_table()  — 指标对比 DataFrame
    plot_metrics_radar()     — 雷达图（研究展示用）
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from backtest.result import BacktestResult
from analytics.metrics import compute_extended_metrics
from analytics.visualizer import STYLE, _format_xaxis_dates, _maybe_save


# 多标的配色（最多 8 个）
PALETTE = [
    "#1565C0", "#2E7D32", "#C62828", "#F57F17",
    "#6A1B9A", "#00838F", "#37474F", "#AD1457",
]


def compare_equity_curves(
    results: list[BacktestResult],
    save_path: Optional[str | Path] = None,
    title: str = "多标的净值曲线对比",
) -> plt.Figure:
    """
    将多个回测结果的净值曲线绘制在同一张图上。

    参数：
        results:    BacktestResult 列表
        save_path:  保存路径（None = 展示）
        title:      图表标题
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(13, 7),
                                 gridspec_kw={"height_ratios": [3, 1.2]},
                                 sharex=True)
        ax_nav, ax_dd = axes

        for i, result in enumerate(results):
            color = PALETTE[i % len(PALETTE)]
            eq    = result.equity_curve
            nav   = eq["portfolio_value"] / result.initial_capital
            m     = result.metrics_dict()

            label = (
                f"{result.ticker}  "
                f"({m['total_return']:+.1f}%  DD:{m['max_drawdown']:.1f}%  "
                f"Sharpe:{m['sharpe_ratio']:.2f})"
            )
            ax_nav.plot(nav.index, nav.values, color=color,
                        linewidth=1.6, label=label)
            ax_dd.plot(eq.index, eq["drawdown"] * 100,
                       color=color, linewidth=1.0, alpha=0.8)
            ax_dd.fill_between(eq.index, eq["drawdown"] * 100, 0,
                               color=color, alpha=0.12)

        ax_nav.axhline(1.0, color="#BBBBBB", linewidth=0.8, linestyle=":")
        ax_nav.set_ylabel("净值（初始=1.0）")
        ax_nav.set_title(title, fontsize=12, fontweight="bold")
        ax_nav.legend(loc="upper left", fontsize=8)
        ax_nav.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

        ax_dd.axhline(0, color="#AAAAAA", linewidth=0.8)
        ax_dd.set_ylabel("回撤 (%)")
        ax_dd.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        _format_xaxis_dates(ax_dd)

        fig.tight_layout()
        _maybe_save(fig, save_path)
        return fig


def compare_metrics_table(results: list[BacktestResult]) -> pd.DataFrame:
    """
    生成多标的指标对比 DataFrame，便于打印和导出。
    """
    rows = []
    for result in results:
        m = compute_extended_metrics(result)
        rows.append({
            "标的":         m["ticker"],
            "总收益(%)":    m["total_return_pct"],
            "年化收益(%)":  m["annualized_return_pct"],
            "最大回撤(%)":  m["max_drawdown_pct"],
            "年化波动(%)":  m["annualized_vol_pct"],
            "夏普比率":     m["sharpe_ratio"],
            "Sortino":      m["sortino_ratio"],
            "卡玛比率":     m["calmar_ratio"],
            "VaR95(%)":     m["var_95_pct"],
            "交易次数":     m["n_trades"],
            "胜率(%)":      m["win_rate_pct"],
            "盈亏因子":     m["profit_factor"],
            "恢复因子":     m["recovery_factor"],
            "平均持仓(天)": m["avg_holding_days"],
        })
    return pd.DataFrame(rows)


def plot_metrics_radar(
    results: list[BacktestResult],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    雷达图：对比多标的的关键指标。
    适合研究报告和展示材料。

    指标维度（均归一化到 [0,1]）：
        总收益、夏普比率、胜率、盈亏因子、1-|最大回撤|
    """
    with plt.rc_context(STYLE):
        categories = ["总收益", "夏普比率", "Sortino", "胜率", "1-|最大回撤|"]
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # 闭合

        fig, ax = plt.subplots(figsize=(7, 7),
                               subplot_kw={"projection": "polar"})
        ax.set_facecolor("#FAFAFA")

        # 收集所有数据
        all_vals = []
        for result in results:
            m = compute_extended_metrics(result)
            all_vals.append([
                m["total_return_pct"],
                m["sharpe_ratio"],
                m["sortino_ratio"],
                m["win_rate_pct"],
                100 + m["max_drawdown_pct"],   # 1 - |回撤|
            ])

        # 归一化（min-max 到 [0.1, 1]）
        arr = np.array(all_vals, dtype=float)
        col_min = arr.min(axis=0)
        col_max = arr.max(axis=0)
        col_range = col_max - col_min
        col_range[col_range == 0] = 1   # 防止除零
        norm = (arr - col_min) / col_range * 0.9 + 0.1

        for i, (result, vals) in enumerate(zip(results, norm.tolist())):
            color = PALETTE[i % len(PALETTE)]
            vals += vals[:1]
            ax.plot(angles, vals, color=color, linewidth=2,
                    label=result.ticker)
            ax.fill(angles, vals, color=color, alpha=0.15)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, size=10)
        ax.set_yticklabels([])
        ax.set_title("策略指标雷达图", size=12, fontweight="bold", pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig
