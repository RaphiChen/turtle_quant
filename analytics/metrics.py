"""
analytics/metrics.py
---------------------
扩展风险收益指标计算。

Phase 4 的 BacktestResult 已含基础指标（Sharpe、最大回撤、胜率等）。
本模块提供更完整的分析指标，供报告生成和研究使用。

包含指标：
    Sortino 比率    — 只惩罚下行波动
    Calmar 比率     — 年化收益 / 最大回撤（Phase 4 已含）
    VaR (95%)       — 5% 分位日度损失
    CVaR (95%)      — 条件 VaR（尾部期望损失）
    月度收益率      — 按月聚合，用于热力图
    最大连续亏损数   — 连续亏损次数
    平均持仓天数    — 每笔交易平均持有时长
    恢复因子        — 总收益 / |最大回撤|

使用方式：
    from analytics.metrics import compute_extended_metrics
    metrics = compute_extended_metrics(result)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from backtest.result import BacktestResult


def compute_extended_metrics(result: BacktestResult) -> dict:
    """
    计算并返回完整指标字典（基础 + 扩展）。

    返回值键名说明（所有比率类已年化，百分比类已乘以 100）：
        基础指标（来自 BacktestResult）：
            ticker, initial_capital, final_value
            total_return_pct, annualized_return_pct
            max_drawdown_pct, sharpe_ratio, calmar_ratio
            n_trades, win_rate_pct, avg_win_rmb, avg_loss_rmb, profit_factor

        扩展指标（本模块新增）：
            sortino_ratio
            var_95_pct       — 日度 VaR（95% 置信）
            cvar_95_pct      — 日度 CVaR（95% 置信）
            recovery_factor  — total_return / |max_drawdown|
            max_consec_losses
            avg_holding_days
            annualized_vol_pct
            downside_vol_pct
            total_commission_rmb
            total_pnl_rmb

        月度指标（用于热力图）：
            monthly_returns  — pd.Series，index=Period('YYYY-MM')
    """
    base = result.metrics_dict()
    equity = result.equity_curve
    trades = result.trades
    daily_ret = equity["daily_return"].dropna()

    ext = {}

    # --- Sortino 比率 ---
    # 只用下行收益率计算波动率（负收益）
    downside_ret = daily_ret[daily_ret < 0]
    downside_std = downside_ret.std() * np.sqrt(252)
    if downside_std > 0:
        ext["sortino_ratio"] = round(
            (result.annualized_return / downside_std), 4
        )
    else:
        ext["sortino_ratio"] = 0.0

    # --- 年化波动率 & 下行波动率 ---
    ext["annualized_vol_pct"]  = round(daily_ret.std() * np.sqrt(252) * 100, 2)
    ext["downside_vol_pct"]    = round(downside_std * 100, 2)

    # --- VaR & CVaR（95% 置信，日度）---
    if len(daily_ret) >= 20:
        var_95  = daily_ret.quantile(0.05)           # 5% 分位 → 95% VaR
        cvar_95 = daily_ret[daily_ret <= var_95].mean()
        ext["var_95_pct"]  = round(var_95 * 100, 4)
        ext["cvar_95_pct"] = round(cvar_95 * 100, 4)
    else:
        ext["var_95_pct"]  = None
        ext["cvar_95_pct"] = None

    # --- 恢复因子 ---
    mdd = abs(result.max_drawdown)
    if mdd > 0:
        ext["recovery_factor"] = round(result.total_return / mdd, 4)
    else:
        ext["recovery_factor"] = None

    # --- 交易统计扩展 ---
    if not trades.empty:
        sells = trades[trades["action"] == "SELL"]

        # 最大连续亏损
        if not sells.empty:
            pnl_signs = (sells["pnl"] > 0).astype(int).values
            ext["max_consec_losses"] = _max_consecutive(pnl_signs, value=0)
            ext["max_consec_wins"]   = _max_consecutive(pnl_signs, value=1)
        else:
            ext["max_consec_losses"] = 0
            ext["max_consec_wins"]   = 0

        # 平均持仓天数（BUY 到下一个 SELL 的日历天数）
        ext["avg_holding_days"] = _calc_avg_holding_days(trades)

        # 总手续费
        ext["total_commission_rmb"] = round(trades["commission"].sum(), 2)

        # 总实现盈亏
        ext["total_pnl_rmb"] = round(sells["pnl"].sum(), 2)

    else:
        ext.update({
            "max_consec_losses":    0,
            "max_consec_wins":      0,
            "avg_holding_days":     None,
            "total_commission_rmb": 0.0,
            "total_pnl_rmb":        0.0,
        })

    # --- 月度收益率（用于热力图）---
    ext["monthly_returns"] = _compute_monthly_returns(equity)

    # 合并基础指标（重命名为带单位的格式，方便报告引用）
    combined = {
        "ticker":               base["ticker"],
        "initial_capital":      base["initial_capital"],
        "final_value":          base["final_value"],
        "total_return_pct":     base["total_return"],
        "annualized_return_pct":base["annualized_return"],
        "max_drawdown_pct":     base["max_drawdown"],
        "sharpe_ratio":         base["sharpe_ratio"],
        "calmar_ratio":         base["calmar_ratio"],
        "n_trades":             base["n_trades"],
        "win_rate_pct":         base["win_rate"],
        "avg_win_rmb":          base["avg_win_rmb"],
        "avg_loss_rmb":         base["avg_loss_rmb"],
        "profit_factor":        base["profit_factor"],
        "strategy":             base["strategy"],
        "system":               base["system"],
        "entry_period":         base["entry_period"],
        "exit_period":          base["exit_period"],
    }
    combined.update(ext)
    return combined


def _max_consecutive(arr: np.ndarray, value: int) -> int:
    """计算数组中连续出现 value 的最大次数"""
    max_run = 0
    current = 0
    for v in arr:
        if v == value:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return max_run


def _calc_avg_holding_days(trades: pd.DataFrame) -> float | None:
    """
    计算平均持仓天数。
    方法：找到每组 BUY/BUY_ADD→SELL 的首次买入到卖出的天数差。
    """
    if trades.empty:
        return None

    holding_days = []
    entry_date = None

    for _, row in trades.iterrows():
        if row["action"] == "BUY" and entry_date is None:
            entry_date = row["date"]
        elif row["action"] == "SELL" and entry_date is not None:
            days = (pd.Timestamp(row["date"]) - pd.Timestamp(entry_date)).days
            holding_days.append(days)
            entry_date = None

    if not holding_days:
        return None
    return round(float(np.mean(holding_days)), 1)


def _compute_monthly_returns(equity: pd.DataFrame) -> pd.Series:
    """
    将每日净值转换为月度收益率。

    返回：pd.Series，index=Period('YYYY-MM')，values=月度收益率（小数）
    """
    pv = equity["portfolio_value"].copy()
    pv.index = pd.DatetimeIndex(pv.index)

    # 取每月最后一个交易日的净值
    monthly_pv = pv.resample("ME").last()
    monthly_ret = monthly_pv.pct_change().dropna()
    monthly_ret.index = monthly_ret.index.to_period("M")
    return monthly_ret


def metrics_to_report_string(metrics: dict) -> str:
    """
    将指标字典格式化为易读的字符串，用于 AI 报告的 prompt 输入。
    """
    lines = [
        f"标的：{metrics.get('ticker', 'N/A')}",
        f"策略：海龟交易 System {metrics.get('system', '?')}（"
        f"入场周期 {metrics.get('entry_period', '?')} 日，"
        f"出场周期 {metrics.get('exit_period', '?')} 日）",
        "",
        "【收益指标】",
        f"  初始资金：    {metrics.get('initial_capital', 0):>12,.0f} RMB",
        f"  期末净值：    {metrics.get('final_value', 0):>12,.2f} RMB",
        f"  总收益率：    {metrics.get('total_return_pct', 0):>11.2f} %",
        f"  年化收益率：  {metrics.get('annualized_return_pct', 0):>11.2f} %",
        "",
        "【风险指标】",
        f"  最大回撤：    {metrics.get('max_drawdown_pct', 0):>11.2f} %",
        f"  年化波动率：  {metrics.get('annualized_vol_pct', 0):>11.2f} %",
        f"  下行波动率：  {metrics.get('downside_vol_pct', 0):>11.2f} %",
        f"  日度 VaR(95%)：{metrics.get('var_95_pct', 'N/A'):>10} %",
        f"  日度CVaR(95%)：{metrics.get('cvar_95_pct', 'N/A'):>10} %",
        "",
        "【风险调整收益】",
        f"  夏普比率：    {metrics.get('sharpe_ratio', 0):>12.4f}",
        f"  Sortino 比率：{metrics.get('sortino_ratio', 0):>12.4f}",
        f"  卡玛比率：    {metrics.get('calmar_ratio', 0):>12.4f}",
        f"  恢复因子：    {metrics.get('recovery_factor', 'N/A')}",
        "",
        "【交易统计】",
        f"  交易次数：    {metrics.get('n_trades', 0):>12}",
        f"  胜率：        {metrics.get('win_rate_pct', 0):>11.2f} %",
        f"  平均盈利：    {metrics.get('avg_win_rmb', 0):>12,.2f} RMB",
        f"  平均亏损：    {metrics.get('avg_loss_rmb', 0):>12,.2f} RMB",
        f"  盈亏因子：    {metrics.get('profit_factor', 0):>12.4f}",
        f"  最大连续亏损：{metrics.get('max_consec_losses', 0):>12} 次",
        f"  平均持仓天数：{metrics.get('avg_holding_days', 'N/A')}",
        f"  总手续费：    {metrics.get('total_commission_rmb', 0):>12,.2f} RMB",
    ]
    return "\n".join(lines)
