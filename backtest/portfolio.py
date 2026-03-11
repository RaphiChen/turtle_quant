"""
backtest/portfolio.py
----------------------
多标的组合回测。

设计决策（MVP）：
    等额资本分配：每个标的获得 initial_capital / n_assets
    各标的独立回测，最后合并结果。

这样设计的原因：
    - 简单透明，每个标的的表现可独立分析
    - 总投入资本 = initial_capital（便于与单标的比较）
    - Phase 5 升级为共享资金池 + 动态仓位时，只需替换 PortfolioBacktest

组合净值 = 各标的净值之和
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from config.models import TurtleQuantConfig
from backtest.engine import BacktestEngine
from backtest.result import BacktestResult
from strategies.base import BaseStrategy


@dataclass
class PortfolioResult:
    """多标的组合回测结果"""

    individual: dict[str, BacktestResult]   # {ticker: BacktestResult}
    config:     TurtleQuantConfig
    portfolio_equity: pd.DataFrame           # 组合每日净值（各标的相加）

    # ------------------------------------------------------------------
    # 组合层指标
    # ------------------------------------------------------------------

    @property
    def initial_capital(self) -> float:
        return self.config.backtest.initial_capital

    @property
    def tickers(self) -> list[str]:
        return list(self.individual.keys())

    @property
    def final_value(self) -> float:
        return self.portfolio_equity["portfolio_value"].iloc[-1]

    @property
    def total_return(self) -> float:
        return (self.final_value - self.initial_capital) / self.initial_capital

    @property
    def annualized_return(self) -> float:
        n_days = len(self.portfolio_equity)
        if n_days < 2:
            return 0.0
        years = n_days / 252
        return (self.final_value / self.initial_capital) ** (1 / years) - 1

    @property
    def max_drawdown(self) -> float:
        return self.portfolio_equity["drawdown"].min()

    @property
    def sharpe_ratio(self) -> float:
        daily_ret = self.portfolio_equity["daily_return"].dropna()
        if daily_ret.std() == 0:
            return 0.0
        return (daily_ret.mean() / daily_ret.std()) * np.sqrt(252)

    def comparison_table(self) -> pd.DataFrame:
        """
        生成各标的指标对比表，最后一行为组合汇总。

        列：ticker | total_return | annualized_return | max_drawdown |
            sharpe | n_trades | win_rate | profit_factor
        """
        rows = []
        for ticker, res in self.individual.items():
            m = res.metrics_dict()
            rows.append({
                "标的":       ticker,
                "总收益(%)":  m["total_return"],
                "年化收益(%)":m["annualized_return"],
                "最大回撤(%)":m["max_drawdown"],
                "夏普比率":   m["sharpe_ratio"],
                "交易次数":   m["n_trades"],
                "胜率(%)":    m["win_rate"],
                "盈亏因子":   m["profit_factor"],
            })

        # 组合汇总行
        rows.append({
            "标的":       "【组合】",
            "总收益(%)":  round(self.total_return * 100, 2),
            "年化收益(%)":round(self.annualized_return * 100, 2),
            "最大回撤(%)":round(self.max_drawdown * 100, 2),
            "夏普比率":   round(self.sharpe_ratio, 4),
            "交易次数":   sum(r.n_trades for r in self.individual.values()),
            "胜率(%)":    round(
                np.mean([r.win_rate for r in self.individual.values()]) * 100, 2
            ),
            "盈亏因子":   round(
                float(np.mean([r.profit_factor for r in self.individual.values()
                         if r.profit_factor not in (float("inf"), float("nan"))
                         and r.n_trades > 0]) or 0), 4
            ),
        })

        return pd.DataFrame(rows)

    def summary(self) -> str:
        """打印组合回测摘要"""
        lines = [
            "=" * 65,
            f"  组合回测结果（{len(self.tickers)} 个标的）",
            "=" * 65,
        ]

        for ticker, res in self.individual.items():
            lines.append(
                f"  {ticker:<10}  "
                f"总收益: {res.total_return*100:>7.2f}%  "
                f"最大回撤: {res.max_drawdown*100:>7.2f}%  "
                f"夏普: {res.sharpe_ratio:>6.3f}  "
                f"交易: {res.n_trades:>3}次"
            )

        lines += [
            "-" * 65,
            f"  {'【组合】':<10}  "
            f"总收益: {self.total_return*100:>7.2f}%  "
            f"最大回撤: {self.max_drawdown*100:>7.2f}%  "
            f"夏普: {self.sharpe_ratio:>6.3f}",
            "=" * 65,
        ]
        return "\n".join(lines)

    def export_excel(self, output_dir: str = "outputs/exports") -> "Path":
        """
        导出组合回测 Excel：
            Sheet 1: 对比表
            Sheet 2~N: 各标的交易记录
            Sheet N+1: 组合净值曲线
        """
        from pathlib import Path
        try:
            import openpyxl
        except ImportError:
            raise ImportError("请安装 openpyxl：pip install openpyxl")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        excel_path = out / "portfolio_backtest_result.xlsx"

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            # Sheet 1: 对比表
            self.comparison_table().to_excel(writer, sheet_name="指标对比", index=False)

            # Sheet 2~N: 各标的交易记录
            for ticker, res in self.individual.items():
                if not res.trades.empty:
                    sheet_name = f"{ticker}_交易"[:31]  # Excel 限制 31 字符
                    res.trades.to_excel(writer, sheet_name=sheet_name, index=False)

            # 组合净值
            eq = self.portfolio_equity.copy()
            eq.index.name = "日期"
            eq.to_excel(writer, sheet_name="组合净值")

        print(f"  [导出] 组合 Excel → {excel_path}")
        return excel_path


class PortfolioBacktest:
    """多标的组合回测入口"""

    def __init__(self, config: TurtleQuantConfig):
        self.config = config

    def run(
        self,
        data_dict: dict[str, pd.DataFrame],
        strategy: BaseStrategy,
    ) -> PortfolioResult:
        """
        对多标的执行独立回测后合并结果。

        参数：
            data_dict: {ticker: OHLCV DataFrame}
            strategy:  已实例化的策略对象

        返回：
            PortfolioResult
        """
        n_assets    = len(data_dict)
        alloc_cap   = self.config.backtest.initial_capital / n_assets

        print(f"\n{'='*50}")
        print(f"  组合回测：{n_assets} 个标的，各分配 {alloc_cap:,.0f} RMB")
        print(f"{'='*50}")

        individual: dict[str, BacktestResult] = {}

        for ticker, data in data_dict.items():
            print(f"\n  [{ticker}] 生成信号...")
            signals_df = strategy.generate_signals(data)

            # 创建该标的专用配置（修改分配资金）
            asset_config = self.config.model_copy(deep=True)
            asset_config.backtest.initial_capital = alloc_cap

            engine = BacktestEngine(asset_config)
            result = engine.run(signals_df, ticker=ticker)
            individual[ticker] = result

            print(f"  [{ticker}] 完成 → "
                  f"总收益: {result.total_return*100:.2f}%  "
                  f"最大回撤: {result.max_drawdown*100:.2f}%  "
                  f"交易: {result.n_trades}次")

        # ---- 合并净值曲线 ----
        portfolio_equity = self._combine_equity_curves(individual, alloc_cap)

        return PortfolioResult(
            individual        = individual,
            config            = self.config,
            portfolio_equity  = portfolio_equity,
        )

    @staticmethod
    def _combine_equity_curves(
        individual: dict[str, BacktestResult],
        alloc_cap: float,
    ) -> pd.DataFrame:
        """
        将各标的净值曲线对齐后相加，得到组合净值曲线。

        对齐方式：取各标的日期交集（inner join），
        确保组合净值每天都有完整数据。
        """
        # 提取各标的 portfolio_value，按公共日期对齐
        pv_dict = {
            ticker: res.equity_curve["portfolio_value"]
            for ticker, res in individual.items()
        }
        pv_df = pd.DataFrame(pv_dict).dropna()

        portfolio_pv = pv_df.sum(axis=1).rename("portfolio_value")
        total_initial = alloc_cap * len(individual)

        result = pd.DataFrame({"portfolio_value": portfolio_pv})
        result["daily_return"]      = result["portfolio_value"].pct_change()
        result["cumulative_return"] = result["portfolio_value"] / total_initial - 1
        rolling_max                  = result["portfolio_value"].cummax()
        result["drawdown"]           = (
            (result["portfolio_value"] - rolling_max) / rolling_max
        )

        return result
