"""
backtest/result.py
------------------
回测结果容器。

BacktestResult 包含：
    - equity_curve : 每日净值 DataFrame（含现金、持仓、回撤等）
    - trades       : 交易记录 DataFrame
    - metrics      : 汇总指标字典（基础版，Phase 5 扩充）

导出方法：
    export_csv()   → 生成 trade_log.csv + daily_pnl.csv
    export_excel() → 生成多 Sheet Excel（便于与 VBA/Excel 对照）
    summary()      → 打印指标摘要
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from config.models import TurtleQuantConfig


@dataclass
class BacktestResult:
    """单标的回测结果"""

    ticker:          str
    config:          TurtleQuantConfig
    equity_curve:    pd.DataFrame      # index=date, 列见下方说明
    trades:          pd.DataFrame      # 交易记录
    initial_capital: float

    # equity_curve 列说明：
    #   cash             : 当日可用现金（RMB）
    #   shares           : 当日持仓股数
    #   close            : 当日收盘价
    #   portfolio_value  : 当日总净值 = cash + shares × close
    #   daily_return     : 当日收益率（%变动）
    #   cumulative_return: 累计收益率（从初始资金算起）
    #   drawdown         : 当日回撤（相对历史峰值）

    # ------------------------------------------------------------------
    # 基础指标（Phase 5 由 analytics 模块扩充）
    # ------------------------------------------------------------------

    @property
    def final_value(self) -> float:
        return self.equity_curve["portfolio_value"].iloc[-1]

    @property
    def total_return(self) -> float:
        """总收益率"""
        return (self.final_value - self.initial_capital) / self.initial_capital

    @property
    def annualized_return(self) -> float:
        """年化收益率（CAGR）"""
        n_days = len(self.equity_curve)
        if n_days < 2:
            return 0.0
        years = n_days / 252
        return (self.final_value / self.initial_capital) ** (1 / years) - 1

    @property
    def max_drawdown(self) -> float:
        """最大回撤（负数，如 -0.20 = 最大回撤 20%）"""
        return self.equity_curve["drawdown"].min()

    @property
    def sharpe_ratio(self) -> float:
        """
        夏普比率（简化版，无风险利率设为 0）
        = 年化收益率 / 年化波动率
        """
        daily_ret = self.equity_curve["daily_return"].dropna()
        if daily_ret.std() == 0:
            return 0.0
        return (daily_ret.mean() / daily_ret.std()) * np.sqrt(252)

    @property
    def calmar_ratio(self) -> float:
        """卡玛比率 = 年化收益率 / |最大回撤|"""
        mdd = abs(self.max_drawdown)
        if mdd == 0:
            return 0.0
        return self.annualized_return / mdd

    @property
    def n_trades(self) -> int:
        """完整交易次数（仅统计卖出，代表一个完整 round-trip 的次数）"""
        if self.trades.empty:
            return 0
        return (self.trades["action"] == "SELL").sum()

    @property
    def win_rate(self) -> float:
        """胜率 = 盈利交易次数 / 总交易次数"""
        sells = self.trades[self.trades["action"] == "SELL"]
        if sells.empty:
            return 0.0
        return (sells["pnl"] > 0).sum() / len(sells)

    @property
    def avg_win(self) -> float:
        """平均盈利（RMB）"""
        sells = self.trades[self.trades["action"] == "SELL"]
        wins = sells[sells["pnl"] > 0]["pnl"]
        return wins.mean() if not wins.empty else 0.0

    @property
    def avg_loss(self) -> float:
        """平均亏损（RMB，负数）"""
        sells = self.trades[self.trades["action"] == "SELL"]
        losses = sells[sells["pnl"] < 0]["pnl"]
        return losses.mean() if not losses.empty else 0.0

    @property
    def profit_factor(self) -> float:
        """盈亏因子 = 总盈利 / |总亏损|"""
        sells = self.trades[self.trades["action"] == "SELL"]
        gross_profit = sells[sells["pnl"] > 0]["pnl"].sum()
        gross_loss   = abs(sells[sells["pnl"] < 0]["pnl"].sum())
        if gross_loss == 0:
            return float("inf")
        return gross_profit / gross_loss

    def metrics_dict(self) -> dict:
        """返回所有基础指标的字典（方便导出到 Excel）"""
        return {
            "ticker":             self.ticker,
            "initial_capital":    self.initial_capital,
            "final_value":        round(self.final_value, 2),
            "total_return":       round(self.total_return * 100, 2),       # %
            "annualized_return":  round(self.annualized_return * 100, 2),  # %
            "max_drawdown":       round(self.max_drawdown * 100, 2),       # %
            "sharpe_ratio":       round(self.sharpe_ratio, 4),
            "calmar_ratio":       round(self.calmar_ratio, 4),
            "n_trades":           self.n_trades,
            "win_rate":           round(self.win_rate * 100, 2),           # %
            "avg_win_rmb":        round(self.avg_win, 2),
            "avg_loss_rmb":       round(self.avg_loss, 2),
            "profit_factor":      round(self.profit_factor, 4),
            "strategy":           self.config.strategy.name,
            "system":             self.config.strategy.system,
            "entry_period":       self.config.strategy.entry_period,
            "exit_period":        self.config.strategy.exit_period,
        }

    # ------------------------------------------------------------------
    # 打印摘要
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """回测结果摘要字符串"""
        m = self.metrics_dict()
        lines = [
            "=" * 55,
            f"  回测结果：{self.ticker}",
            "=" * 55,
            f"  初始资金:    {self.initial_capital:>15,.0f} RMB",
            f"  期末净值:    {m['final_value']:>15,.2f} RMB",
            f"  总收益率:    {m['total_return']:>14.2f} %",
            f"  年化收益率:  {m['annualized_return']:>14.2f} %",
            f"  最大回撤:    {m['max_drawdown']:>14.2f} %",
            f"  夏普比率:    {m['sharpe_ratio']:>15.4f}",
            f"  卡玛比率:    {m['calmar_ratio']:>15.4f}",
            "-" * 55,
            f"  交易次数:    {m['n_trades']:>15}",
            f"  胜率:        {m['win_rate']:>14.2f} %",
            f"  平均盈利:    {m['avg_win_rmb']:>15,.2f} RMB",
            f"  平均亏损:    {m['avg_loss_rmb']:>15,.2f} RMB",
            f"  盈亏因子:    {m['profit_factor']:>15.4f}",
            "=" * 55,
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 导出方法
    # ------------------------------------------------------------------

    def export_csv(self, output_dir: str | Path = "outputs/exports") -> dict[str, Path]:
        """
        导出为两个 CSV 文件：
            {ticker}_trade_log.csv  — 交易记录
            {ticker}_daily_pnl.csv  — 每日净值

        返回：{文件描述: 文件路径} 字典
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        paths = {}

        # 交易记录
        if not self.trades.empty:
            trade_path = out / f"{self.ticker}_trade_log.csv"
            self.trades.to_csv(trade_path, index=False, encoding="utf-8-sig")
            paths["trade_log"] = trade_path
            print(f"  [导出] 交易记录 → {trade_path}")

        # 每日净值
        pnl_path = out / f"{self.ticker}_daily_pnl.csv"
        self.equity_curve.to_csv(pnl_path, encoding="utf-8-sig")
        paths["daily_pnl"] = pnl_path
        print(f"  [导出] 每日净值 → {pnl_path}")

        return paths

    def export_excel(self, output_dir: str | Path = "outputs/exports") -> Path:
        """
        导出多 Sheet Excel 文件，便于与 Excel/VBA 结果对照：
            Sheet 1: 指标摘要
            Sheet 2: 交易记录
            Sheet 3: 每日净值

        返回：Excel 文件路径
        """
        try:
            import openpyxl
        except ImportError:
            raise ImportError("请安装 openpyxl：pip install openpyxl")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        excel_path = out / f"{self.ticker}_backtest_result.xlsx"

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            # Sheet 1: 指标摘要
            metrics_df = pd.DataFrame([self.metrics_dict()]).T.reset_index()
            metrics_df.columns = ["指标", "数值"]
            metrics_df.to_excel(writer, sheet_name="指标摘要", index=False)

            # Sheet 2: 交易记录
            if not self.trades.empty:
                self.trades.to_excel(writer, sheet_name="交易记录", index=False)
            else:
                pd.DataFrame(["无交易记录"]).to_excel(
                    writer, sheet_name="交易记录", index=False, header=False
                )

            # Sheet 3: 每日净值
            eq = self.equity_curve.copy()
            eq.index.name = "日期"
            eq.columns = ["现金(RMB)", "持仓股数", "收盘价", "总净值(RMB)",
                          "当日收益率", "累计收益率", "回撤"]
            eq.to_excel(writer, sheet_name="每日净值")

        print(f"  [导出] Excel → {excel_path}")
        return excel_path
