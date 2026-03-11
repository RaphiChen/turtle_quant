"""
strategies/base.py
-------------------
抽象策略基类。

所有策略必须继承 BaseStrategy 并实现 generate_signals()。
这个设计保证：
- 回测引擎只依赖这个接口，不关心策略内部实现
- 新增策略只需继承，不修改引擎（开闭原则）

信号 DataFrame 格式约定：
    signal:      1=做多, -1=做空, 0=无信号（当日触发入场）
    position:    1=持多仓, -1=持空仓, 0=空仓（当前持仓状态）
    stop_price:  当前止损价格（NaN 表示无仓位）
    atr:         当日 ATR 值（N）
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import pandas as pd
from config.models import StrategyConfig


class BaseStrategy(ABC):
    """所有策略的抽象基类"""

    name: str = "base"  # 子类覆盖

    def __init__(self, config: StrategyConfig):
        self.config = config

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成交易信号。

        输入：
            data: 标准 OHLCV DataFrame（DatetimeIndex）

        返回：
            在原 data 上添加以下列的 DataFrame：
                - signal:     0 / 1 / -1
                - position:   0 / 1 / -1
                - stop_price: float or NaN
                - atr:        float
                - units:      int（当前持仓 unit 数）
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(system={self.config.system})"
