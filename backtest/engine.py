"""
backtest/engine.py
------------------
单标的回测引擎。

职责：
    接收策略生成的 signals_df（含 signal / units / stop_price / atr 列），
    按日执行交易逻辑，计算资金变化、建立净值曲线和交易记录。

核心流程（每个交易日）：
    ① 当日开始：以昨日持仓 × 今日收盘价 mark-to-market
    ② 处理信号：
        signal == 1  → 计算 Unit 大小，买入，扣手续费
        signal == 2  → 同上，加仓
        signal == -1 → 确定出场价（止损 or 通道），卖出，结算 PnL
    ③ 记录当日状态：现金、持仓、净值

【止损执行价判断逻辑】
    strategy 信号循环已判断是否止损，但没记录出场原因。
    engine 在执行 signal == -1 时，重新检查：
        today_low <= active_stop → 以 active_stop 价格出场（止损）
        否则                     → 以 today_close 出场（通道出场）
    这样不依赖 strategy 内部状态，引擎自洽。

【Unit 大小计算公式】
    unit_shares = floor( (equity × risk_per_unit) / atr )
    含义：若价格移动 1N（=ATR），该 Unit 的损失 = unit_shares × atr = equity × risk_per_unit
    即：每 Unit 最多损失账户净值的 1%。
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from config.models import TurtleQuantConfig
from backtest.trade import Trade, trades_to_dataframe
from backtest.result import BacktestResult


class BacktestEngine:
    """单标的回测引擎"""

    def __init__(self, config: TurtleQuantConfig):
        self.config = config

    def run(
        self,
        signals_df: pd.DataFrame,
        ticker: str = "UNKNOWN",
    ) -> BacktestResult:
        """
        执行回测，返回 BacktestResult。

        参数：
            signals_df: strategy.generate_signals() 的输出 DataFrame
                        必须包含列: open, high, low, close, atr,
                                   signal, units, stop_price
            ticker:     标的代码（用于交易记录和文件命名）

        返回：
            BacktestResult 对象
        """
        cfg          = self.config
        initial_cap  = cfg.backtest.initial_capital
        commission   = cfg.backtest.one_side_commission

        # ---- 初始化状态 ----
        cash           = initial_cap
        shares         = 0
        position_cost  = 0.0        # 当前仓位累计买入成本（含手续费）
        active_stop    = np.nan     # 当前有效止损价
        trades: list[Trade] = []
        daily_records: list[dict] = []
        trade_id       = 0

        for date, row in signals_df.iterrows():
            signal     = int(row["signal"])
            close      = row["close"]
            today_low  = row["low"]
            atr        = row["atr"]

            # 当日净值（信号执行前，mark-to-market）
            equity = cash + shares * close

            # =====================================================
            # 信号执行
            # =====================================================

            if signal == 1 and not np.isnan(atr) and atr > 0:
                # --- 新开仓 ---
                unit_sz  = self._calc_unit_size(equity, atr)
                cost, comm = self._buy_cost(unit_sz, close, commission)

                if cost <= cash:
                    shares        += unit_sz
                    cash          -= cost
                    position_cost += cost
                    active_stop    = _safe_float(row["stop_price"])
                    trade_id      += 1
                    trades.append(Trade(
                        trade_id    = trade_id,
                        ticker      = ticker,
                        date        = date,
                        action      = "BUY",
                        shares      = unit_sz,
                        price       = close,
                        commission  = comm,
                        units_after = int(row["units"]),
                    ))
                else:
                    # 资金不足，跳过本次信号（真实情况下会调整 unit 大小）
                    pass

            elif signal == 2 and not np.isnan(atr) and atr > 0:
                # --- 加仓（Pyramid）---
                unit_sz  = self._calc_unit_size(equity, atr)
                cost, comm = self._buy_cost(unit_sz, close, commission)

                if cost <= cash:
                    shares        += unit_sz
                    cash          -= cost
                    position_cost += cost
                    active_stop    = _safe_float(row["stop_price"])
                    trade_id      += 1
                    trades.append(Trade(
                        trade_id    = trade_id,
                        ticker      = ticker,
                        date        = date,
                        action      = "BUY_ADD",
                        shares      = unit_sz,
                        price       = close,
                        commission  = comm,
                        units_after = int(row["units"]),
                    ))

            elif signal == -1 and shares > 0:
                # --- 平仓（止损 or 通道出场）---
                if not np.isnan(active_stop) and today_low <= active_stop:
                    exit_price   = active_stop
                    exit_reason  = "stop_loss"
                else:
                    exit_price   = close
                    exit_reason  = "channel_exit"

                proceeds, comm = self._sell_proceeds(shares, exit_price, commission)
                pnl             = proceeds - position_cost

                cash           += proceeds
                trade_id       += 1
                trades.append(Trade(
                    trade_id    = trade_id,
                    ticker      = ticker,
                    date        = date,
                    action      = "SELL",
                    shares      = shares,
                    price       = exit_price,
                    commission  = comm,
                    units_after = 0,
                    exit_reason = exit_reason,
                    pnl         = pnl,
                ))

                # 重置仓位状态
                shares        = 0
                position_cost = 0.0
                active_stop   = np.nan

            # =====================================================
            # 记录当日状态（信号执行后）
            # =====================================================
            portfolio_value = cash + shares * close
            daily_records.append({
                "date":             date,
                "cash":             round(cash, 2),
                "shares":           shares,
                "close":            close,
                "portfolio_value":  round(portfolio_value, 2),
            })

        # ---- 构建 equity_curve DataFrame ----
        equity_df = pd.DataFrame(daily_records).set_index("date")
        equity_df["daily_return"]      = equity_df["portfolio_value"].pct_change()
        equity_df["cumulative_return"] = equity_df["portfolio_value"] / initial_cap - 1
        rolling_max                     = equity_df["portfolio_value"].cummax()
        equity_df["drawdown"]          = (
            (equity_df["portfolio_value"] - rolling_max) / rolling_max
        )

        trades_df = trades_to_dataframe(trades)

        return BacktestResult(
            ticker          = ticker,
            config          = self.config,
            equity_curve    = equity_df,
            trades          = trades_df,
            initial_capital = initial_cap,
        )

    # ------------------------------------------------------------------
    # 内部工具方法
    # ------------------------------------------------------------------

    def _calc_unit_size(self, equity: float, atr: float) -> int:
        """
        计算 Unit 大小（股数）。

        公式：unit_shares = equity × risk_per_unit / atr
        逻辑：若价格移动 1N，亏损 = shares × atr = equity × risk_per_unit

        返回至少 1 股（避免出现 0）。
        """
        risk_amount = equity * self.config.strategy.risk_per_unit
        unit_shares = int(risk_amount / atr)
        return max(1, unit_shares)

    @staticmethod
    def _buy_cost(shares: int, price: float, commission_rate: float) -> tuple[float, float]:
        """
        计算买入总成本和手续费。

        返回：(total_cost, commission_amount)
        total_cost = shares × price × (1 + commission_rate)
        """
        gross   = shares * price
        comm    = gross * commission_rate
        return gross + comm, comm

    @staticmethod
    def _sell_proceeds(
        shares: int,
        price: float,
        commission_rate: float,
    ) -> tuple[float, float]:
        """
        计算卖出净收入和手续费。

        返回：(net_proceeds, commission_amount)
        net_proceeds = shares × price × (1 - commission_rate)
        """
        gross  = shares * price
        comm   = gross * commission_rate
        return gross - comm, comm


def _safe_float(val) -> float:
    """将可能的 NaN 安全转为 float"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    return float(val)
