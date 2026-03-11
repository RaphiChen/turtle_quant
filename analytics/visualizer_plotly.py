"""
analytics/visualizer_plotly.py
--------------------------------
Plotly 交互式图表库（供 Streamlit Dashboard 使用）。

相比 matplotlib 版本的优势：
    - 可缩放 / 拖拽 / 悬停查看数值
    - 价格信号图：清晰显示唐奇安通道 + 买卖点位
    - 净值曲线：悬停直接看日期和金额
    - 多标的对比：可点击图例隐藏/显示单条线

图表列表：
    plot_price_signals()       — 价格走势 + 唐奇安通道 + 买卖信号（核心图）
    plot_equity_curve()        — 净值曲线（含买入持有对比）
    plot_drawdown()            — 回撤面积图
    plot_monthly_heatmap()     — 月度收益热力图
    plot_trade_distribution()  — 交易 PnL 分布
    plot_portfolio_comparison()— 多标的净值对比
"""

from __future__ import annotations
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from backtest.result import BacktestResult
from analytics.metrics import compute_extended_metrics

# ── 颜色常量 ─────────────────────────────────────────────────
C_STRATEGY   = "#1565C0"    # 策略净值
C_BENCHMARK  = "#90A4AE"    # 基准
C_BUY        = "#2E7D32"    # 买入信号
C_SELL       = "#C62828"    # 卖出信号
C_CHANNEL_UP = "#1565C0"    # 入场通道
C_CHANNEL_DN = "#C62828"    # 出场通道
C_DRAWDOWN   = "#EF9A9A"    # 回撤填充
C_PRICE      = "#37474F"    # 价格线

PALETTE = [
    "#1565C0", "#2E7D32", "#C62828",
    "#F57F17", "#6A1B9A", "#00838F", "#37474F", "#AD1457",
]

LAYOUT_BASE = dict(
    paper_bgcolor = "#FAFAFA",
    plot_bgcolor  = "#FAFAFA",
    font          = dict(family="Arial, sans-serif", size=12, color="#333"),
    legend        = dict(bgcolor="rgba(255,255,255,0.8)",
                         bordercolor="#DDD", borderwidth=1),
    margin        = dict(l=60, r=30, t=50, b=50),
    hovermode     = "x unified",
)


# ════════════════════════════════════════════════════════════
# 1. 价格走势 + 唐奇安通道 + 买卖信号（最直观的核心图）
# ════════════════════════════════════════════════════════════

def plot_price_signals(
    signals_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    ticker: str,
    height: int = 500,
) -> go.Figure:
    """
    价格走势图，叠加：
        - 收盘价（灰黑线）
        - 入场通道上轨（蓝虚线）
        - 出场通道下轨（红虚线）
        - 通道区间填充（浅蓝透明）
        - 买入信号（绿色上三角）
        - 加仓信号（深绿上三角，小号）
        - 卖出信号（红色下三角）
        - 止损卖出（红色 × 号）

    这是最能直观说明策略逻辑的图表。
    """
    fig = go.Figure()

    dates = signals_df.index

    # ── 通道填充（entry_channel 到 exit_channel 之间的半透明区域）──
    valid = signals_df["entry_channel"].notna() & signals_df["exit_channel"].notna()
    if valid.any():
        fill_dates = dates[valid]
        fig.add_trace(go.Scatter(
            x     = list(fill_dates) + list(fill_dates[::-1]),
            y     = list(signals_df.loc[valid, "entry_channel"]) +
                    list(signals_df.loc[valid, "exit_channel"][::-1]),
            fill  = "toself",
            fillcolor = "rgba(21, 101, 192, 0.06)",
            line  = dict(color="rgba(0,0,0,0)"),
            name  = "通道区间",
            hoverinfo = "skip",
            showlegend = True,
        ))

    # ── 入场通道上轨 ──
    fig.add_trace(go.Scatter(
        x    = dates,
        y    = signals_df["entry_channel"],
        name = "入场通道",
        line = dict(color=C_CHANNEL_UP, width=1.2, dash="dot"),
        opacity = 0.8,
        hovertemplate = "入场通道: %{y:.3f}<extra></extra>",
    ))

    # ── 出场通道下轨 ──
    fig.add_trace(go.Scatter(
        x    = dates,
        y    = signals_df["exit_channel"],
        name = "出场通道",
        line = dict(color=C_CHANNEL_DN, width=1.2, dash="dot"),
        opacity = 0.8,
        hovertemplate = "出场通道: %{y:.3f}<extra></extra>",
    ))

    # ── 收盘价主线 ──
    fig.add_trace(go.Scatter(
        x    = dates,
        y    = signals_df["close"],
        name = "收盘价",
        line = dict(color=C_PRICE, width=1.6),
        hovertemplate = "%{x|%Y-%m-%d}<br>收盘价: %{y:.3f}<extra></extra>",
    ))

    # ── 交易信号标记 ──
    if not trades_df.empty:
        # 将交易日期对齐到 signals_df 的价格（用于标记高度）
        trade_dates = pd.to_datetime(trades_df["date"])

        def _get_close(date):
            try:
                return float(signals_df.loc[signals_df.index == date, "close"].iloc[0])
            except Exception:
                return float(trades_df.loc[trades_df["date"] == date, "price"].iloc[0])

        buys = trades_df[trades_df["action"] == "BUY"]
        adds = trades_df[trades_df["action"] == "BUY_ADD"]
        sells_chan  = trades_df[(trades_df["action"] == "SELL") &
                                (trades_df["exit_reason"] == "channel_exit")]
        sells_stop  = trades_df[(trades_df["action"] == "SELL") &
                                (trades_df["exit_reason"] == "stop_loss")]

        def _add_signal(df, symbol, color, name, size=12):
            if df.empty:
                return
            prices = [_get_close(d) for d in df["date"]]
            pnl    = df["pnl"].tolist() if "pnl" in df.columns else [0] * len(df)
            fig.add_trace(go.Scatter(
                x    = pd.to_datetime(df["date"]),
                y    = prices,
                mode = "markers",
                name = name,
                marker = dict(symbol=symbol, size=size, color=color,
                              line=dict(color="white", width=1)),
                hovertemplate = (
                    f"<b>{name}</b><br>"
                    "%{x|%Y-%m-%d}<br>"
                    "价格: %{y:.3f}<br>"
                    + ("<b>PnL: ¥%{customdata:,.0f}</b>" if any(p != 0 for p in pnl) else "")
                    + "<extra></extra>"
                ),
                customdata = pnl,
            ))

        _add_signal(buys,       "triangle-up",    C_BUY,  "新开仓", 14)
        _add_signal(adds,       "triangle-up",    "#4CAF50", "加仓", 10)
        _add_signal(sells_chan, "triangle-down",  C_SELL, "通道出场", 14)
        _add_signal(sells_stop, "x",              "#880E4F", "止损出场", 12)

    layout = {**LAYOUT_BASE}
    layout["legend"] = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    fig.update_layout(
        **layout,
        title  = f"{ticker} — 价格走势 · 唐奇安通道 · 交易信号",
        height = height,
        xaxis  = dict(showgrid=True, gridcolor="#EEEEEE"),
        yaxis  = dict(title="价格 (RMB)", showgrid=True, gridcolor="#EEEEEE"),
    )
    return fig


# ════════════════════════════════════════════════════════════
# 2. 净值曲线（含买入持有基准）
# ════════════════════════════════════════════════════════════

def plot_equity_curve(result: BacktestResult, height: int = 420) -> go.Figure:
    """净值曲线，含买入持有基准对比和关键指标注释"""
    eq      = result.equity_curve
    initial = result.initial_capital
    nav     = eq["portfolio_value"] / initial

    fig = go.Figure()

    # 买入持有基准
    if "close" in eq.columns:
        bh = eq["close"] / eq["close"].iloc[0]
        fig.add_trace(go.Scatter(
            x    = eq.index,
            y    = bh,
            name = "买入持有",
            line = dict(color=C_BENCHMARK, width=1.5, dash="dash"),
            hovertemplate = "%{x|%Y-%m-%d}<br>买入持有: %{y:.3f}<extra></extra>",
        ))

    # 基准线 1.0
    fig.add_hline(y=1.0, line_dash="dot", line_color="#BBBBBB", line_width=1)

    # 策略净值
    fig.add_trace(go.Scatter(
        x    = eq.index,
        y    = nav,
        name = "策略净值",
        line = dict(color=C_STRATEGY, width=2),
        fill = "tozeroy",
        fillcolor = "rgba(21, 101, 192, 0.06)",
        hovertemplate = (
            "%{x|%Y-%m-%d}<br>"
            "净值: %{y:.4f}<br>"
            "金额: ¥%{customdata:,.0f}<extra></extra>"
        ),
        customdata = eq["portfolio_value"],
    ))

    m   = result.metrics_dict()
    ext = compute_extended_metrics(result)

    eq_layout = {**LAYOUT_BASE}
    eq_layout["legend"] = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    fig.update_layout(
        **eq_layout,
        title  = (
            f"{result.ticker} — 净值曲线  |  "
            f"总收益 {m['total_return']:+.1f}%  "
            f"最大回撤 {m['max_drawdown']:.1f}%  "
            f"夏普 {m['sharpe_ratio']:.3f}"
        ),
        height = height,
        xaxis  = dict(showgrid=True, gridcolor="#EEEEEE"),
        yaxis  = dict(title="净值（初始=1.0）", showgrid=True, gridcolor="#EEEEEE",
                      tickformat=".2f"),
    )
    return fig


# ════════════════════════════════════════════════════════════
# 3. 回撤面积图
# ════════════════════════════════════════════════════════════

def plot_drawdown(result: BacktestResult, height: int = 280) -> go.Figure:
    """回撤面积图，红色填充，标注最大回撤日"""
    dd  = result.equity_curve["drawdown"] * 100
    mdd_idx = dd.idxmin()
    mdd_val = dd.min()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x    = dd.index,
        y    = dd.values,
        fill = "tozeroy",
        fillcolor = "rgba(198, 40, 40, 0.20)",
        line = dict(color=C_SELL, width=1),
        name = "回撤",
        hovertemplate = "%{x|%Y-%m-%d}<br>回撤: %{y:.2f}%<extra></extra>",
    ))

    # 最大回撤标注
    fig.add_annotation(
        x    = mdd_idx,
        y    = mdd_val,
        text = f"最大回撤<br>{mdd_val:.2f}%",
        showarrow  = True,
        arrowhead  = 2,
        arrowcolor = C_SELL,
        font  = dict(color=C_SELL, size=11),
        bgcolor = "rgba(255,255,255,0.8)",
        bordercolor = C_SELL,
        borderwidth = 1,
    )

    fig.add_hline(y=0, line_color="#AAAAAA", line_width=1)

    fig.update_layout(
        **LAYOUT_BASE,
        title  = f"{result.ticker} — 回撤",
        height = height,
        xaxis  = dict(showgrid=True, gridcolor="#EEEEEE"),
        yaxis  = dict(title="回撤 (%)", showgrid=True, gridcolor="#EEEEEE",
                      ticksuffix="%"),
        showlegend = False,
    )
    return fig


# ════════════════════════════════════════════════════════════
# 4. 月度收益热力图
# ════════════════════════════════════════════════════════════

def plot_monthly_heatmap(result: BacktestResult, height: int = 320) -> go.Figure:
    """Plotly 月度收益热力图（可悬停查看精确数值）"""
    ext     = compute_extended_metrics(result)
    monthly = ext["monthly_returns"]

    if monthly is None or len(monthly) == 0:
        return go.Figure().update_layout(title="月度数据不足")

    df = (monthly * 100).reset_index()
    df.columns = ["period", "return"]
    df["year"]  = df["period"].dt.year
    df["month"] = df["period"].dt.month

    pivot = df.pivot(index="year", columns="month", values="return")
    months_cn = ["1月","2月","3月","4月","5月","6月",
                 "7月","8月","9月","10月","11月","12月"]
    col_labels = [months_cn[m-1] for m in pivot.columns]

    zmax = max(abs(pivot.max().max()), abs(pivot.min().min()), 1)

    fig = go.Figure(go.Heatmap(
        z    = pivot.values,
        x    = col_labels,
        y    = [str(y) for y in pivot.index],
        colorscale  = "RdYlGn",
        zmid  = 0,
        zmin  = -zmax,
        zmax  = zmax,
        text  = [[f"{v:.1f}%" if not np.isnan(v) else ""
                  for v in row] for row in pivot.values],
        texttemplate = "%{text}",
        textfont     = dict(size=10),
        hovertemplate = "年份: %{y}<br>月份: %{x}<br>收益率: %{z:.2f}%<extra></extra>",
        colorbar = dict(title="收益率(%)", ticksuffix="%"),
    ))

    hm_layout = {k: v for k, v in LAYOUT_BASE.items() if k != "hovermode"}
    fig.update_layout(
        **hm_layout,
        title     = f"{result.ticker} — 月度收益热力图",
        height    = height,
        xaxis     = dict(side="top"),
        yaxis     = dict(autorange="reversed"),
        hovermode = "closest",
    )
    return fig


# ════════════════════════════════════════════════════════════
# 5. 交易 PnL 分布
# ════════════════════════════════════════════════════════════

def plot_trade_distribution(result: BacktestResult, height: int = 360) -> go.Figure:
    """交易盈亏分布直方图（盈/亏双色对比）"""
    sells = result.trades[result.trades["action"] == "SELL"]
    if sells.empty:
        return go.Figure().update_layout(title="无交易记录")

    pnl   = sells["pnl"].values
    wins  = pnl[pnl > 0]
    losses= pnl[pnl <= 0]

    m   = compute_extended_metrics(result)
    nbins = max(10, len(pnl) // 2)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x    = losses,
        name = f"亏损（{len(losses)}笔）",
        marker_color = C_SELL,
        opacity  = 0.75,
        nbinsx   = nbins,
        hovertemplate = "PnL区间: %{x}<br>频次: %{y}<extra></extra>",
    ))
    fig.add_trace(go.Histogram(
        x    = wins,
        name = f"盈利（{len(wins)}笔）",
        marker_color = C_BUY,
        opacity  = 0.75,
        nbinsx   = nbins,
        hovertemplate = "PnL区间: %{x}<br>频次: %{y}<extra></extra>",
    ))

    # 平均线
    fig.add_vline(x=0, line_color="black", line_width=1, line_dash="dash")
    if m["avg_win_rmb"]:
        fig.add_vline(x=m["avg_win_rmb"], line_color=C_BUY,
                      line_dash="dot", line_width=1.5,
                      annotation_text=f"均盈 ¥{m['avg_win_rmb']:,.0f}",
                      annotation_font_color=C_BUY)
    if m["avg_loss_rmb"]:
        fig.add_vline(x=m["avg_loss_rmb"], line_color=C_SELL,
                      line_dash="dot", line_width=1.5,
                      annotation_text=f"均亏 ¥{m['avg_loss_rmb']:,.0f}",
                      annotation_font_color=C_SELL,
                      annotation_position="top left")

    fig.update_layout(
        **LAYOUT_BASE,
        title   = (
            f"{result.ticker} — 交易 PnL 分布  |  "
            f"胜率 {m['win_rate_pct']:.1f}%  "
            f"盈亏因子 {m['profit_factor']:.2f}"
        ),
        height  = height,
        barmode = "overlay",
        xaxis   = dict(title="单笔 PnL (RMB)", showgrid=True, gridcolor="#EEE",
                       tickformat=","),
        yaxis   = dict(title="频次", showgrid=True, gridcolor="#EEE"),
    )
    return fig


# ════════════════════════════════════════════════════════════
# 6. 多标的净值对比
# ════════════════════════════════════════════════════════════

def plot_portfolio_comparison(
    results: list[BacktestResult],
    height: int = 480,
) -> go.Figure:
    """多标的净值曲线 + 回撤子图对比"""
    fig = make_subplots(
        rows = 2, cols = 1,
        shared_xaxes = True,
        row_heights  = [0.65, 0.35],
        vertical_spacing = 0.04,
    )

    for i, result in enumerate(results):
        color = PALETTE[i % len(PALETTE)]
        eq    = result.equity_curve
        nav   = eq["portfolio_value"] / result.initial_capital
        m     = result.metrics_dict()
        label = (
            f"{result.ticker} "
            f"({m['total_return']:+.1f}% | "
            f"DD:{m['max_drawdown']:.1f}% | "
            f"SR:{m['sharpe_ratio']:.2f})"
        )

        # 净值
        fig.add_trace(go.Scatter(
            x    = eq.index, y = nav,
            name = label,
            line = dict(color=color, width=1.8),
            hovertemplate = "%{x|%Y-%m-%d}<br>净值: %{y:.4f}<extra></extra>",
        ), row=1, col=1)

        # 回撤
        # hex → rgba
        hex_c = color.lstrip("#")
        r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
        fill_c = f"rgba({r},{g},{b},0.15)"

        fig.add_trace(go.Scatter(
            x    = eq.index,
            y    = eq["drawdown"] * 100,
            name = result.ticker,
            line = dict(color=color, width=1),
            fill = "tozeroy",
            fillcolor = fill_c,
            showlegend = False,
            hovertemplate = "%{x|%Y-%m-%d}<br>回撤: %{y:.2f}%<extra></extra>",
        ), row=2, col=1)

    fig.add_hline(y=1.0, line_dash="dot", line_color="#CCC", line_width=1, row=1, col=1)
    fig.add_hline(y=0,   line_color="#CCC", line_width=1, row=2, col=1)

    port_layout = {**LAYOUT_BASE}
    port_layout["legend"] = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    fig.update_layout(
        **port_layout,
        title  = "多标的净值曲线对比",
        height = height,
    )
    fig.update_yaxes(title_text="净值", tickformat=".2f", row=1, col=1)
    fig.update_yaxes(title_text="回撤(%)", ticksuffix="%", row=2, col=1)
    return fig
