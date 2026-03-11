"""
backtest/trade.py
-----------------
交易记录数据类。

每笔交易（买入/加仓/卖出）生成一条 Trade 记录，
所有记录汇总成 trade_log DataFrame 导出。

Trade 字段说明：
    trade_id    : 自增交易编号（从 1 开始）
    ticker      : 标的代码
    date        : 交易日期
    action      : 'BUY'=新开仓, 'BUY_ADD'=加仓, 'SELL'=平仓
    shares      : 成交股数
    price       : 成交价格（RMB/股）
    commission  : 本次手续费（RMB）
    units_after : 交易后的持仓 Unit 数
    exit_reason : 出场原因（'stop_loss' / 'channel_exit' / ''）
    pnl         : 本次交易实现盈亏（仅 SELL 时有意义）
    trade_value : 成交金额（shares × price）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal
import pandas as pd


@dataclass
class Trade:
    """单笔交易记录"""
    trade_id:    int
    ticker:      str
    date:        pd.Timestamp
    action:      Literal["BUY", "BUY_ADD", "SELL"]
    shares:      int
    price:       float
    commission:  float
    units_after: int
    exit_reason: str   = ""     # 'stop_loss' | 'channel_exit' | ''
    pnl:         float = 0.0    # 仅 SELL 时填入

    @property
    def trade_value(self) -> float:
        return self.shares * self.price

    def to_dict(self) -> dict:
        return {
            "trade_id":    self.trade_id,
            "ticker":      self.ticker,
            "date":        self.date,
            "action":      self.action,
            "shares":      self.shares,
            "price":       round(self.price, 4),
            "trade_value": round(self.trade_value, 2),
            "commission":  round(self.commission, 2),
            "units_after": self.units_after,
            "exit_reason": self.exit_reason,
            "pnl":         round(self.pnl, 2),
        }


def trades_to_dataframe(trades: list[Trade]) -> pd.DataFrame:
    """
    将 Trade 列表转为 DataFrame，空列表时返回空 DataFrame（含正确列名）。
    """
    columns = [
        "trade_id", "ticker", "date", "action",
        "shares", "price", "trade_value", "commission",
        "units_after", "exit_reason", "pnl",
    ]
    if not trades:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame([t.to_dict() for t in trades])
    df["date"] = pd.to_datetime(df["date"])
    return df[columns]
