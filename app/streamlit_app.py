# -*- coding: utf-8 -*-
"""
app/streamlit_app.py  (v2 — Plotly 交互版)
--------------------------------------------
运行：
    cd turtle_quant
    python3 -m streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")

import io, traceback
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from config.models import TurtleQuantConfig, StrategyConfig, BacktestConfig
from data.loaders.csv_loader import CSVDataLoader
from strategies.turtle import TurtleStrategy
from backtest.engine import BacktestEngine
from backtest.portfolio import PortfolioBacktest, PortfolioResult
from backtest.result import BacktestResult
from analytics.metrics import compute_extended_metrics, metrics_to_report_string
from analytics.visualizer_plotly import (
    plot_price_signals,
    plot_equity_curve,
    plot_drawdown,
    plot_monthly_heatmap,
    plot_trade_distribution,
    plot_portfolio_comparison,
)
from analytics.comparator import compare_metrics_table
from ai_reports.generator import ReportGenerator


# ════════════════════════════════════════════════════════════
# 页面配置
# ════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="TurtleQuant",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* 顶部标题 */
.tq-title   { font-size:1.7rem; font-weight:700; color:#1A237E; line-height:1.1; }
.tq-sub     { font-size:0.82rem; color:#888; margin-bottom:18px; }

/* 指标卡片 */
div[data-testid="metric-container"] {
    background: #F0F4FF;
    border: 1px solid #C5CAE9;
    border-left: 4px solid #3F51B5;
    border-radius: 6px;
    padding: 10px 14px;
}

/* 分节线 */
.section-title {
    font-size:1.05rem; font-weight:600; color:#1A237E;
    border-bottom: 2px solid #E8EAF6;
    padding-bottom: 4px; margin-top: 20px; margin-bottom: 12px;
}

/* 状态徽章 */
.badge {
    display:inline-block; padding:2px 8px; border-radius:12px;
    font-size:0.78rem; font-weight:600;
}
.badge-green { background:#E8F5E9; color:#2E7D32; }
.badge-red   { background:#FFEBEE; color:#C62828; }

/* 隐藏默认 Streamlit 底部 */
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# 工具函数
# ════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_data_cached(ticker: str) -> pd.DataFrame:
    loader = CSVDataLoader(data_dir="data/sample")
    return loader.load(ticker)


def get_available_tickers() -> list[str]:
    p = Path("data/sample")
    tickers = []
    for f in sorted(p.glob("*.csv")):
        name = f.stem.replace("sample_", "")
        if "generate" not in name:
            tickers.append(name)
    return tickers or ["510300"]


def run_backtest_core(tickers: list[str], cfg: TurtleQuantConfig) -> dict:
    """运行回测，返回统一格式的结果字典"""
    strategy = TurtleStrategy(cfg.strategy)

    if len(tickers) == 1:
        t       = tickers[0]
        data    = load_data_cached(t)
        signals = strategy.generate_signals(data)
        result  = BacktestEngine(cfg).run(signals, ticker=t)
        return {
            "mode":       "single",
            "result":     result,
            "signals_df": signals,
            "tickers":    tickers,
        }
    else:
        loader    = CSVDataLoader(data_dir="data/sample")
        data_dict = loader.load_multiple(tickers, align=True)
        port      = PortfolioBacktest(cfg).run(data_dict, strategy)

        # 为每个标的单独保存 signals（用于价格信号图）
        signals_map = {}
        for t, data in data_dict.items():
            signals_map[t] = strategy.generate_signals(data)

        return {
            "mode":        "portfolio",
            "port_result": port,
            "signals_map": signals_map,
            "tickers":     tickers,
        }


def result_to_excel_bytes(result: BacktestResult) -> bytes:
    buf = io.BytesIO()
    ext = compute_extended_metrics(result)
    meta = {k: v for k, v in ext.items()
            if k != "monthly_returns" and not isinstance(v, pd.Series)}
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame([meta]).T.reset_index().rename(
            columns={"index": "指标", 0: "数值"}
        ).to_excel(w, sheet_name="指标摘要", index=False)
        if not result.trades.empty:
            result.trades.to_excel(w, sheet_name="交易记录", index=False)
        result.equity_curve.to_excel(w, sheet_name="每日净值")
    buf.seek(0)
    return buf.getvalue()


def generate_report_md(result: BacktestResult) -> str:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        gen  = ReportGenerator()
        path = gen.generate(result, output_dir=tmp)
        return path.read_text(encoding="utf-8")


# ════════════════════════════════════════════════════════════
# Sidebar
# ════════════════════════════════════════════════════════════

def render_sidebar() -> tuple[list[str], TurtleQuantConfig]:
    with st.sidebar:
        st.markdown("## 📈 TurtleQuant")
        st.caption("海龟交易法则 · AI 量化研究工具")
        st.divider()

        # ── 数据 ──
        st.markdown("**📂 标的选择**")
        available = get_available_tickers()
        tickers = st.multiselect(
            "选择标的（多选=组合回测）",
            options=available,
            default=[available[0]],
            label_visibility="collapsed",
        )
        if not tickers:
            tickers = [available[0]]

        st.divider()

        # ── 策略 ──
        st.markdown("**🐢 策略配置**")
        system = st.radio("System", [1, 2], horizontal=True,
                          help="System 1=短期（20日），System 2=长期（55日）")

        col_a, col_b = st.columns(2)
        if system == 1:
            entry_p = col_a.number_input("入场周期", 5, 100, 20, key="ep")
            exit_p  = col_b.number_input("出场周期", 3,  50, 10, key="xp")
        else:
            entry_p = col_a.number_input("入场周期", 5, 100, 55, key="ep")
            exit_p  = col_b.number_input("出场周期", 3,  50, 20, key="xp")

        atr_p        = st.slider("ATR 周期", 5, 40, 20)
        risk_u       = st.slider("每 Unit 风险 (%)", 0.5, 3.0, 1.0, 0.1)
        max_u        = st.slider("最大 Units", 1, 6, 4)
        stop_atr     = st.slider("止损倍数 (×N)", 1.0, 4.0, 2.0, 0.5)

        st.divider()

        # ── 资金 ──
        st.markdown("**💰 资金配置**")
        capital = st.number_input("初始资金 (RMB)", 100_000, 50_000_000,
                                  1_000_000, 100_000, format="%d")
        comm    = st.slider("双边手续费 (%)", 0.1, 1.0, 0.3, 0.05)

        st.divider()

        run_clicked = st.button("▶  运行回测", type="primary",
                                use_container_width=True)

        # 构建配置
        s_cfg = StrategyConfig(
            system=system,
            s1_entry_period=entry_p if system == 1 else 20,
            s1_exit_period =exit_p  if system == 1 else 10,
            s2_entry_period=entry_p if system == 2 else 55,
            s2_exit_period =exit_p  if system == 2 else 20,
            atr_period=atr_p,
            risk_per_unit=risk_u / 100,
            max_units=max_u,
            stop_loss_atr=stop_atr,
        )
        cfg = TurtleQuantConfig(
            strategy=s_cfg,
            backtest=BacktestConfig(
                initial_capital=float(capital),
                commission_rate=comm / 100,
            ),
        )

        if run_clicked:
            st.session_state.update({
                "run_triggered": True,
                "run_tickers":   tickers,
                "run_cfg":       cfg,
                "bt_data":       None,
                "report_md":     None,
            })

        # 当前配置摘要
        if st.session_state.get("bt_data"):
            st.divider()
            st.caption("上次回测配置")
            prev_cfg: TurtleQuantConfig = st.session_state.get("run_cfg", cfg)
            st.caption(
                f"System {prev_cfg.strategy.system}  |  "
                f"入场 {prev_cfg.strategy.entry_period}日  |  "
                f"资金 ¥{prev_cfg.backtest.initial_capital:,.0f}"
            )

    return tickers, cfg


# ════════════════════════════════════════════════════════════
# 欢迎页
# ════════════════════════════════════════════════════════════

def render_welcome():
    st.markdown('<div class="tq-title">TurtleQuant 📈</div>', unsafe_allow_html=True)
    st.markdown('<div class="tq-sub">AI-Enhanced Quantitative Research Workflow · 基于《海龟交易法则》</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**🐢 海龟交易法则**\n\n"
                "唐奇安通道突破入场 · ATR 动态仓位 · "
                "System 1/2 双系统 · 加仓/止损规则")
    with c2:
        st.info("**📊 完整回测引擎**\n\n"
                "单标的 & 组合回测 · 精确手续费模拟 · "
                "15+ 风险指标 · Excel/CSV 导出")
    with c3:
        st.info("**🤖 AI 研究报告**\n\n"
                "Claude API 驱动 · 月度热力图 · "
                "多标对比 · 策略信号可视化")

    st.divider()
    st.markdown("#### 快速开始")
    st.markdown("""
    1. 在 **左侧侧边栏** 选择标的（支持多选，组合回测）
    2. 选择 **海龟 System**（1=短期20日突破，2=长期55日突破）
    3. 调整参数后点击 **▶ 运行回测**
    4. 在三个 Tab 中查看结果、分析、导出
    """)

    st.divider()

    # 展示策略逻辑示意
    st.markdown("#### 海龟交易法则核心逻辑")
    cols = st.columns(4)
    logic = [
        ("1. 入场", "收盘价突破 N 日最高点\n→ 开仓第 1 个 Unit"),
        ("2. 加仓", "每涨 0.5N 追加 1 Unit\n→ 最多 4 Units"),
        ("3. 止损", "持仓跌破 入场价 - 2N\n→ 全部平仓"),
        ("4. 出场", "收盘价跌破 M 日最低点\n→ 通道出场"),
    ]
    for col, (title, desc) in zip(cols, logic):
        with col:
            st.markdown(f"**{title}**")
            st.caption(desc)

    st.markdown("---")
    st.caption("可用数据：510300（沪深300）· 159949（创业板）· 510500（中证500）")


# ════════════════════════════════════════════════════════════
# Tab 1：回测结果
# ════════════════════════════════════════════════════════════

def render_tab1(bt_data: dict):
    is_portfolio = bt_data["mode"] == "portfolio"

    if is_portfolio:
        _render_tab1_portfolio(bt_data)
    else:
        _render_tab1_single(bt_data)


def _render_tab1_single(bt_data: dict):
    result: BacktestResult = bt_data["result"]
    signals_df = bt_data["signals_df"]
    m   = result.metrics_dict()
    ext = compute_extended_metrics(result)

    # ── 指标卡片 ──
    c1, c2, c3, c4, c5 = st.columns(5)
    sign_ret  = "+" if m["total_return"] >= 0 else ""
    sign_ann  = "+" if m["annualized_return"] >= 0 else ""
    c1.metric("总收益率",    f"{sign_ret}{m['total_return']:.2f}%",
              f"年化 {sign_ann}{m['annualized_return']:.2f}%")
    c2.metric("最大回撤",    f"{m['max_drawdown']:.2f}%",
              f"恢复因子 {ext['recovery_factor'] or 'N/A'}", delta_color="inverse")
    c3.metric("夏普比率",    f"{m['sharpe_ratio']:.4f}",
              f"Sortino {ext['sortino_ratio']:.4f}")
    c4.metric("胜率",        f"{m['win_rate']:.1f}%",
              f"盈亏因子 {m['profit_factor']:.2f}")
    c5.metric("交易次数",    f"{m['n_trades']} 次",
              f"均持 {ext['avg_holding_days'] or '-'} 天")

    st.divider()

    # ── 价格信号图（最直观的核心图）──
    st.markdown('<div class="section-title">价格走势 · 唐奇安通道 · 买卖信号</div>',
                unsafe_allow_html=True)
    st.caption("蓝虚线=入场通道 | 红虚线=出场通道 | ▲=买入 | ▼=通道出场 | ×=止损出场")
    fig_sig = plot_price_signals(signals_df, result.trades, result.ticker, height=480)
    st.plotly_chart(fig_sig, use_container_width=True)

    # ── 净值 + 回撤 ──
    st.markdown('<div class="section-title">净值曲线 & 回撤</div>',
                unsafe_allow_html=True)
    fig_eq = plot_equity_curve(result, height=380)
    st.plotly_chart(fig_eq, use_container_width=True)

    fig_dd = plot_drawdown(result, height=240)
    st.plotly_chart(fig_dd, use_container_width=True)

    # ── 交易记录 ──
    st.markdown('<div class="section-title">交易记录</div>', unsafe_allow_html=True)
    _render_trade_table(result)


def _render_tab1_portfolio(bt_data: dict):
    port: PortfolioResult = bt_data["port_result"]

    # 组合指标卡片
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("组合总收益",   f"{port.total_return*100:+.2f}%",
              f"年化 {port.annualized_return*100:+.2f}%")
    c2.metric("组合最大回撤", f"{port.max_drawdown*100:.2f}%", delta_color="inverse")
    c3.metric("组合夏普",     f"{port.sharpe_ratio:.4f}")
    total_t = sum(r.n_trades for r in port.individual.values())
    c4.metric("总交易次数",   f"{total_t} 次")

    st.divider()

    # 各标的对比图
    st.markdown('<div class="section-title">各标的净值曲线对比</div>',
                unsafe_allow_html=True)
    fig = plot_portfolio_comparison(list(port.individual.values()), height=460)
    st.plotly_chart(fig, use_container_width=True)

    # 各标的价格信号图（折叠）
    st.markdown('<div class="section-title">各标的信号详情</div>',
                unsafe_allow_html=True)
    signals_map = bt_data.get("signals_map", {})
    for ticker, result in port.individual.items():
        with st.expander(f"📊 {ticker} — 价格信号图"):
            if ticker in signals_map:
                fig_s = plot_price_signals(
                    signals_map[ticker], result.trades, ticker, height=380
                )
                st.plotly_chart(fig_s, use_container_width=True)

    # 指标对比表
    st.markdown('<div class="section-title">指标对比</div>', unsafe_allow_html=True)
    tbl = port.comparison_table()
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    # 各标的交易记录
    st.markdown('<div class="section-title">交易记录明细</div>', unsafe_allow_html=True)
    for ticker, result in port.individual.items():
        with st.expander(f"📋 {ticker} 交易记录（{result.n_trades} 笔）"):
            _render_trade_table(result)


def _render_trade_table(result: BacktestResult):
    if result.trades.empty:
        st.info("无交易记录")
        return

    df = result.trades.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    # 颜色样式
    def _style(row):
        if row["action"] == "SELL":
            c = "#C8E6C9" if row["pnl"] > 0 else "#FFCDD2"
            return [f"background-color:{c}"] * len(row)
        if row["action"] == "BUY_ADD":
            return ["background-color:#E3F2FD"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df.style.apply(_style, axis=1)
          .format({"price": "{:.4f}", "trade_value": "{:,.0f}",
                   "commission": "{:,.0f}", "pnl": "{:+,.0f}"}),
        use_container_width=True,
        hide_index=True,
        height=min(400, 40 + len(df) * 35),
    )

    # 快速统计
    sells = df[df["action"] == "SELL"]
    if not sells.empty:
        cA, cB, cC = st.columns(3)
        cA.caption(f"🟢 盈利 {(sells['pnl'] > 0).sum()} 笔 / "
                   f"🔴 亏损 {(sells['pnl'] <= 0).sum()} 笔")
        cB.caption(f"总 PnL: ¥{sells['pnl'].sum():+,.0f}")
        cC.caption(f"总手续费: ¥{df['commission'].sum():,.0f}")


# ════════════════════════════════════════════════════════════
# Tab 2：深度分析
# ════════════════════════════════════════════════════════════

def render_tab2(bt_data: dict):
    is_portfolio = bt_data["mode"] == "portfolio"
    result = (
        bt_data["result"] if not is_portfolio
        else list(bt_data["port_result"].individual.values())[0]
    )

    # ── 月度热力图 ──
    st.markdown('<div class="section-title">月度收益热力图</div>',
                unsafe_allow_html=True)
    st.caption("绿色=正收益，红色=负收益 | 悬停查看精确数值")
    fig = plot_monthly_heatmap(result, height=300)
    st.plotly_chart(fig, use_container_width=True)

    # ── 交易分布 ──
    st.markdown('<div class="section-title">交易 PnL 分布</div>',
                unsafe_allow_html=True)
    fig = plot_trade_distribution(result, height=340)
    st.plotly_chart(fig, use_container_width=True)

    # ── System 1 vs 2 对比（单标的） ──
    if not is_portfolio:
        st.markdown('<div class="section-title">System 1 vs System 2 对比</div>',
                    unsafe_allow_html=True)
        if st.button("▶  运行对比", key="sys_cmp"):
            ticker = bt_data["tickers"][0]
            with st.spinner("对比计算中..."):
                cfg1 = TurtleQuantConfig.default()
                cfg2 = TurtleQuantConfig.default()
                cfg2.strategy.system = 2
                data = load_data_cached(ticker)
                s1 = TurtleStrategy(cfg1.strategy)
                s2 = TurtleStrategy(cfg2.strategy)
                r1 = BacktestEngine(cfg1).run(s1.generate_signals(data),
                                              ticker=f"{ticker} S1(20)")
                r2 = BacktestEngine(cfg2).run(s2.generate_signals(data),
                                              ticker=f"{ticker} S2(55)")
            fig = plot_portfolio_comparison([r1, r2], height=440)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                compare_metrics_table([r1, r2]),
                use_container_width=True, hide_index=True,
            )

    # ── 月度收益明细 ──
    st.markdown('<div class="section-title">月度收益明细表</div>',
                unsafe_allow_html=True)
    ext = compute_extended_metrics(result)
    monthly = ext["monthly_returns"]
    if monthly is not None and len(monthly) > 0:
        df = (monthly * 100).round(2).reset_index()
        df.columns = ["月份", "收益率(%)"]
        df["月份"] = df["月份"].astype(str)
        df["年份"] = df["月份"].str[:4]
        df["月"]   = df["月份"].str[5:7] + "月"
        pivot = df.pivot(index="年份", columns="月", values="收益率(%)")
        # 重排月份顺序
        month_order = [f"{i:02d}月" for i in range(1, 13)]
        pivot = pivot[[c for c in month_order if c in pivot.columns]]
        st.dataframe(
            pivot.style.background_gradient(cmap="RdYlGn", axis=None)
                       .format("{:.1f}%", na_rep="-"),
            use_container_width=True,
        )

    # ── 扩展指标卡片 ──
    st.markdown('<div class="section-title">风险指标详情</div>',
                unsafe_allow_html=True)
    ext = compute_extended_metrics(result)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sortino 比率",   f"{ext['sortino_ratio']:.4f}")
    c2.metric("年化波动率",     f"{ext['annualized_vol_pct']:.2f}%")
    c3.metric("VaR 95% (日)",  f"{ext['var_95_pct']:.4f}%")
    c4.metric("CVaR 95% (日)", f"{ext['cvar_95_pct']:.4f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("最大连续亏损",   f"{ext['max_consec_losses']} 次")
    c6.metric("卡玛比率",       f"{ext['calmar_ratio']:.4f}")
    c7.metric("恢复因子",       f"{ext['recovery_factor'] or 'N/A'}")
    c8.metric("总手续费",       f"¥{ext['total_commission_rmb']:,.0f}")


# ════════════════════════════════════════════════════════════
# Tab 3：报告与导出
# ════════════════════════════════════════════════════════════

def render_tab3(bt_data: dict):
    is_portfolio = bt_data["mode"] == "portfolio"
    result = (
        bt_data["result"] if not is_portfolio
        else list(bt_data["port_result"].individual.values())[0]
    )

    # ── 完整指标表 ──
    st.markdown('<div class="section-title">完整指标汇总</div>',
                unsafe_allow_html=True)
    ext = compute_extended_metrics(result)
    meta = {k: v for k, v in ext.items()
            if k != "monthly_returns" and not isinstance(v, pd.Series)}
    mdf = pd.DataFrame({"指标": list(meta.keys()), "数值": list(meta.values())})
    st.dataframe(mdf, use_container_width=True, hide_index=True, height=380)

    st.divider()

    # ── AI 报告 ──
    st.markdown('<div class="section-title">AI 研究报告</div>',
                unsafe_allow_html=True)

    import os
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY", ""))
    if not has_key:
        st.caption("💡 未检测到 ANTHROPIC_API_KEY，将生成结构化模板报告。"
                   "设置环境变量后可获得 Claude 完整分析。")

    col_btn, col_tip = st.columns([1, 4])
    with col_btn:
        gen_btn = st.button("🤖  生成报告", use_container_width=True)

    if gen_btn:
        with st.spinner("生成中..."):
            st.session_state["report_md"] = generate_report_md(result)

    report_md = st.session_state.get("report_md")
    if report_md:
        with st.expander("📄 报告预览", expanded=True):
            st.markdown(report_md)

    st.divider()

    # ── 下载区 ──
    st.markdown('<div class="section-title">导出文件</div>', unsafe_allow_html=True)

    dl1, dl2, dl3, dl4 = st.columns(4)

    with dl1:
        excel_b = result_to_excel_bytes(result)
        st.download_button(
            "📊 Excel 报告",
            data=excel_b,
            file_name=f"{result.ticker}_backtest.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        st.caption("指标 + 交易记录 + 净值")

    with dl2:
        csv_b = result.trades.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📋 交易记录 CSV",
            data=csv_b,
            file_name=f"{result.ticker}_trades.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(f"{len(result.trades)} 条记录")

    with dl3:
        pnl_b = result.equity_curve.to_csv().encode("utf-8-sig")
        st.download_button(
            "📈 净值曲线 CSV",
            data=pnl_b,
            file_name=f"{result.ticker}_pnl.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("每日净值 / 回撤")

    with dl4:
        md_content = report_md or generate_report_md(result)
        if not st.session_state.get("report_md"):
            st.session_state["report_md"] = md_content
        st.download_button(
            "📄 Markdown 报告",
            data=md_content.encode("utf-8"),
            file_name=f"{result.ticker}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.caption("完整研究报告")


# ════════════════════════════════════════════════════════════
# 主函数
# ════════════════════════════════════════════════════════════

def main():
    # 初始化 session state
    for key, default in [
        ("bt_data", None), ("run_triggered", False),
        ("report_md", None), ("run_cfg", None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    tickers, cfg = render_sidebar()

    # 触发回测
    if st.session_state["run_triggered"]:
        st.session_state["run_triggered"] = False
        run_tickers = st.session_state["run_tickers"]
        run_cfg     = st.session_state["run_cfg"]

        progress = st.progress(0, text="准备中...")
        try:
            progress.progress(20, "加载数据...")
            progress.progress(50, f"回测 {', '.join(run_tickers)}...")
            bt_data = run_backtest_core(run_tickers, run_cfg)
            progress.progress(90, "生成图表...")
            st.session_state["bt_data"] = bt_data
            progress.progress(100, "完成 ✅")
            progress.empty()
        except Exception as e:
            progress.empty()
            st.error(f"回测出错：{e}")
            st.code(traceback.format_exc())
            return

    bt_data = st.session_state["bt_data"]

    if bt_data is None:
        render_welcome()
        return

    # ── 页面标题 ──
    tickers_str = " + ".join(bt_data["tickers"])
    mode_str    = "组合回测" if bt_data["mode"] == "portfolio" else "单标的回测"
    run_cfg: TurtleQuantConfig = st.session_state.get("run_cfg") or TurtleQuantConfig.default()

    st.markdown(
        f'<div class="tq-title">{tickers_str}</div>'
        f'<div class="tq-sub">'
        f'{mode_str} · 海龟 System {run_cfg.strategy.system} · '
        f'入场 {run_cfg.strategy.entry_period}日 · '
        f'初始资金 ¥{run_cfg.backtest.initial_capital:,.0f} · '
        f'{datetime.now().strftime("%Y-%m-%d %H:%M")}'
        f'</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["📈  回测结果", "🔍  深度分析", "📋  报告导出"])
    with tab1: render_tab1(bt_data)
    with tab2: render_tab2(bt_data)
    with tab3: render_tab3(bt_data)


if __name__ == "__main__":
    main()
