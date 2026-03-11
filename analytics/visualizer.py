"""
analytics/visualizer.py
------------------------
回测结果可视化。

图表风格：简洁、研究工具感，偏 quant lab 而非营销材料。
全部使用 matplotlib，静态 PNG 输出，便于报告嵌入。

提供图表：
    plot_equity_curve()        — 净值曲线（含买入持有基准对比）
    plot_drawdown()            — 回撤图（面积填充）
    plot_monthly_heatmap()     — 月度收益热力图（年 × 月）
    plot_trade_distribution()  — 交易 PnL 分布直方图
    plot_dashboard()           — 2×2 组合 Dashboard

使用示例：
    from analytics.visualizer import Visualizer
    viz = Visualizer(result)
    viz.plot_dashboard(save_path="outputs/charts/510300_dashboard.png")
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.figure import Figure

from backtest.result import BacktestResult
from analytics.metrics import compute_extended_metrics


# ── 全局样式：干净的研究工具风格 ──────────────────────────────
def _get_cjk_font() -> str:
    """检测系统可用的中文字体"""
    import matplotlib.font_manager as fm
    candidates = [
        "Heiti TC", "PingFang SC", "STHeiti", "Hiragino Sans GB",
        "WenQuanYi Micro Hei", "Noto Sans CJK SC", "SimHei", "Microsoft YaHei",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            return font
    return "DejaVu Sans"   # fallback（中文会变方块，但不影响运行）


_CJK_FONT = _get_cjk_font()

STYLE = {
    "figure.facecolor":   "#FAFAFA",
    "axes.facecolor":     "#FAFAFA",
    "axes.edgecolor":     "#CCCCCC",
    "axes.grid":          True,
    "grid.color":         "#E5E5E5",
    "grid.linewidth":     0.8,
    "axes.titlesize":     11,
    "axes.titleweight":   "bold",
    "axes.labelsize":     9,
    "axes.labelcolor":    "#444444",
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "xtick.color":        "#666666",
    "ytick.color":        "#666666",
    "legend.fontsize":    8,
    "legend.framealpha":  0.8,
    "lines.linewidth":    1.5,
    "font.family":        _CJK_FONT,
}

COLOR_POSITIVE = "#2E7D32"   # 深绿
COLOR_NEGATIVE = "#C62828"   # 深红
COLOR_PRIMARY  = "#1565C0"   # 深蓝（净值曲线）
COLOR_GRAY     = "#90A4AE"   # 灰（基准线）
COLOR_FILL     = "#EF9A9A"   # 浅红（回撤填充）


class Visualizer:
    """回测结果可视化器"""

    def __init__(self, result: BacktestResult):
        self.result  = result
        self.metrics = compute_extended_metrics(result)
        self.ticker  = result.ticker

    # ------------------------------------------------------------------
    # 1. 净值曲线
    # ------------------------------------------------------------------

    def plot_equity_curve(
        self,
        ax: Optional[plt.Axes] = None,
        show_benchmark: bool = True,
        save_path: Optional[str | Path] = None,
    ) -> Figure:
        """
        净值曲线图。

        包含：
        - 策略净值曲线（蓝线）
        - 买入持有基准（灰线，等额买入 close 价格）
        - 关键指标标注（总收益、最大回撤、夏普）
        """
        with plt.rc_context(STYLE):
            standalone = ax is None
            if standalone:
                fig, ax = plt.subplots(figsize=(12, 5))
            else:
                fig = ax.get_figure()

            eq  = self.result.equity_curve
            pv  = eq["portfolio_value"]
            initial = self.result.initial_capital

            # 标准化为净值（初始=1.0），方便阅读
            nav = pv / initial

            ax.plot(nav.index, nav.values, color=COLOR_PRIMARY,
                    linewidth=1.8, label="策略净值", zorder=3)

            # 买入持有基准
            if show_benchmark and "close" in eq.columns:
                close = eq["close"]
                bh = close / close.iloc[0]
                ax.plot(bh.index, bh.values, color=COLOR_GRAY,
                        linewidth=1.2, linestyle="--", label="买入持有", zorder=2)

            ax.axhline(1.0, color="#AAAAAA", linewidth=0.8, linestyle=":")

            # 标注最终净值
            final_nav = nav.iloc[-1]
            color = COLOR_POSITIVE if final_nav >= 1 else COLOR_NEGATIVE
            ax.annotate(
                f"  {final_nav:.3f}",
                xy=(nav.index[-1], final_nav),
                fontsize=9, color=color, fontweight="bold",
            )

            # 指标文本框
            m = self.metrics
            info = (
                f"总收益: {m['total_return_pct']:+.1f}%  |  "
                f"最大回撤: {m['max_drawdown_pct']:.1f}%  |  "
                f"夏普: {m['sharpe_ratio']:.3f}  |  "
                f"交易: {m['n_trades']}次"
            )
            ax.set_title(f"{self.ticker} — 净值曲线（海龟 System {m['system']}）")
            ax.text(0.01, 0.02, info, transform=ax.transAxes,
                    fontsize=8, color="#555555",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="#DDDDDD", alpha=0.9))
            ax.set_ylabel("净值（初始=1.0）")
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
            ax.legend(loc="upper left")
            _format_xaxis_dates(ax)

            if standalone:
                fig.tight_layout()
                _maybe_save(fig, save_path)
            return fig

    # ------------------------------------------------------------------
    # 2. 回撤图
    # ------------------------------------------------------------------

    def plot_drawdown(
        self,
        ax: Optional[plt.Axes] = None,
        save_path: Optional[str | Path] = None,
    ) -> Figure:
        """
        回撤图（面积填充，突出最大回撤）。
        """
        with plt.rc_context(STYLE):
            standalone = ax is None
            if standalone:
                fig, ax = plt.subplots(figsize=(12, 3))
            else:
                fig = ax.get_figure()

            dd = self.result.equity_curve["drawdown"] * 100

            ax.fill_between(dd.index, dd.values, 0,
                            color=COLOR_FILL, alpha=0.7, label="回撤")
            ax.plot(dd.index, dd.values, color=COLOR_NEGATIVE,
                    linewidth=0.8, alpha=0.9)

            # 标注最大回撤点
            mdd_idx = dd.idxmin()
            mdd_val = dd.min()
            ax.annotate(
                f"最大回撤\n{mdd_val:.1f}%",
                xy=(mdd_idx, mdd_val),
                xytext=(mdd_idx, mdd_val * 0.5),
                fontsize=8, color=COLOR_NEGATIVE,
                arrowprops=dict(arrowstyle="-", color=COLOR_NEGATIVE,
                                linewidth=0.8),
                ha="center",
            )

            ax.axhline(0, color="#AAAAAA", linewidth=0.8)
            ax.set_title(f"{self.ticker} — 回撤曲线")
            ax.set_ylabel("回撤 (%)")
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
            _format_xaxis_dates(ax)

            if standalone:
                fig.tight_layout()
                _maybe_save(fig, save_path)
            return fig

    # ------------------------------------------------------------------
    # 3. 月度收益热力图
    # ------------------------------------------------------------------

    def plot_monthly_heatmap(
        self,
        ax: Optional[plt.Axes] = None,
        save_path: Optional[str | Path] = None,
    ) -> Figure:
        """
        月度收益热力图：行=年份，列=月份，颜色=收益率高低。
        这是报告中最直观的图表之一。
        """
        with plt.rc_context(STYLE):
            standalone = ax is None
            if standalone:
                fig, ax = plt.subplots(figsize=(12, 4))
            else:
                fig = ax.get_figure()

            monthly = self.metrics["monthly_returns"]
            if monthly is None or len(monthly) == 0:
                ax.text(0.5, 0.5, "月度数据不足", ha="center", va="center",
                        transform=ax.transAxes)
                if standalone:
                    _maybe_save(fig, save_path)
                return fig

            # 构建 年×月 的 pivot 表
            df = monthly.reset_index()
            df.columns = ["period", "return"]
            df["year"]  = df["period"].dt.year
            df["month"] = df["period"].dt.month
            pivot = df.pivot(index="year", columns="month", values="return") * 100

            months = ["Jan","Feb","Mar","Apr","May","Jun",
                      "Jul","Aug","Sep","Oct","Nov","Dec"]
            pivot.columns = [months[m-1] for m in pivot.columns]

            # 色阶：白色居中，绿色正收益，红色负收益
            vmax = max(abs(pivot.max().max()), abs(pivot.min().min()), 1)

            im = ax.imshow(
                pivot.values,
                cmap="RdYlGn",
                vmin=-vmax, vmax=vmax,
                aspect="auto",
            )

            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index)

            # 在每格中写数字
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    val = pivot.values[i, j]
                    if not np.isnan(val):
                        text_color = "white" if abs(val) > vmax * 0.6 else "black"
                        ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                                fontsize=7.5, color=text_color)

            plt.colorbar(im, ax=ax, label="月收益率 (%)", shrink=0.8)
            ax.set_title(f"{self.ticker} — 月度收益热力图")
            ax.set_xlabel("")

            if standalone:
                fig.tight_layout()
                _maybe_save(fig, save_path)
            return fig

    # ------------------------------------------------------------------
    # 4. 交易 PnL 分布
    # ------------------------------------------------------------------

    def plot_trade_distribution(
        self,
        ax: Optional[plt.Axes] = None,
        save_path: Optional[str | Path] = None,
    ) -> Figure:
        """
        交易盈亏分布直方图。
        盈利柱：绿色；亏损柱：红色；0 线：黑色虚线。
        """
        with plt.rc_context(STYLE):
            standalone = ax is None
            if standalone:
                fig, ax = plt.subplots(figsize=(9, 4))
            else:
                fig = ax.get_figure()

            sells = self.result.trades[self.result.trades["action"] == "SELL"]
            if sells.empty:
                ax.text(0.5, 0.5, "无交易记录", ha="center", va="center",
                        transform=ax.transAxes)
                if standalone:
                    _maybe_save(fig, save_path)
                return fig

            pnl = sells["pnl"].values
            wins   = pnl[pnl > 0]
            losses = pnl[pnl <= 0]

            bins = max(10, len(pnl) // 2)
            ax.hist(wins,   bins=bins, color=COLOR_POSITIVE, alpha=0.7,
                    label=f"盈利 ({len(wins)}笔)", edgecolor="white")
            ax.hist(losses, bins=bins, color=COLOR_NEGATIVE, alpha=0.7,
                    label=f"亏损 ({len(losses)}笔)", edgecolor="white")
            ax.axvline(0, color="black", linewidth=1, linestyle="--")

            # 标注平均盈亏
            m = self.metrics
            ax.axvline(m["avg_win_rmb"],  color=COLOR_POSITIVE, linewidth=1,
                       linestyle=":", label=f"均盈 {m['avg_win_rmb']:,.0f}")
            if m["avg_loss_rmb"] != 0:
                ax.axvline(m["avg_loss_rmb"], color=COLOR_NEGATIVE, linewidth=1,
                           linestyle=":", label=f"均亏 {m['avg_loss_rmb']:,.0f}")

            ax.set_title(
                f"{self.ticker} — 交易 PnL 分布  "
                f"（胜率 {m['win_rate_pct']:.1f}%，盈亏比 {m['profit_factor']:.2f}）"
            )
            ax.set_xlabel("单笔 PnL (RMB)")
            ax.set_ylabel("频次")
            ax.xaxis.set_major_formatter(
                mticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
            )
            ax.legend()

            if standalone:
                fig.tight_layout()
                _maybe_save(fig, save_path)
            return fig

    # ------------------------------------------------------------------
    # 5. 2×2 Dashboard（组合图）
    # ------------------------------------------------------------------

    def plot_dashboard(
        self,
        save_path: Optional[str | Path] = None,
    ) -> Figure:
        """
        2×2 组合 Dashboard：
            [左上] 净值曲线
            [左下] 回撤
            [右上] 月度热力图
            [右下] 交易分布
        """
        with plt.rc_context(STYLE):
            fig = plt.figure(figsize=(16, 10))

            # 自定义布局：净值较高，回撤较矮
            gs = fig.add_gridspec(
                3, 2,
                height_ratios=[2.5, 1, 2],
                hspace=0.45, wspace=0.3,
            )
            ax_equity    = fig.add_subplot(gs[0, 0])
            ax_drawdown  = fig.add_subplot(gs[1, 0], sharex=ax_equity)
            ax_heatmap   = fig.add_subplot(gs[0:2, 1])
            ax_dist      = fig.add_subplot(gs[2, :])

            self.plot_equity_curve(ax=ax_equity)
            self.plot_drawdown(ax=ax_drawdown)
            self.plot_monthly_heatmap(ax=ax_heatmap)
            self.plot_trade_distribution(ax=ax_dist)

            m = self.metrics
            fig.suptitle(
                f"TurtleQuant  |  {self.ticker}  |  "
                f"海龟交易 System {m['system']}  |  "
                f"总收益 {m['total_return_pct']:+.1f}%  "
                f"最大回撤 {m['max_drawdown_pct']:.1f}%  "
                f"夏普 {m['sharpe_ratio']:.3f}",
                fontsize=12, fontweight="bold", y=0.98,
            )

            _maybe_save(fig, save_path)
            return fig

    # ------------------------------------------------------------------
    # 一键保存所有图表
    # ------------------------------------------------------------------

    def save_all(self, output_dir: str | Path = "outputs/charts") -> dict[str, Path]:
        """
        保存所有图表到指定目录，返回 {图表名: 文件路径} 字典。
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        paths = {}
        charts = {
            "equity_curve":       self.plot_equity_curve,
            "drawdown":           self.plot_drawdown,
            "monthly_heatmap":    self.plot_monthly_heatmap,
            "trade_distribution": self.plot_trade_distribution,
            "dashboard":          self.plot_dashboard,
        }

        for name, plot_fn in charts.items():
            save_path = out / f"{self.ticker}_{name}.png"
            plot_fn(save_path=save_path)
            plt.close("all")  # 释放内存
            paths[name] = save_path
            print(f"  [图表] {name} → {save_path}")

        return paths


# ── 工具函数 ──────────────────────────────────────────────────

def _format_xaxis_dates(ax: plt.Axes) -> None:
    """格式化 X 轴日期标签"""
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")


def _maybe_save(fig: Figure, save_path: Optional[str | Path]) -> None:
    """若指定了路径则保存，否则调用 plt.show()（notebook 环境）"""
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    else:
        plt.tight_layout()
        plt.show()
