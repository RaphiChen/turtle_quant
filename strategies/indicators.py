"""
strategies/indicators.py
-------------------------
技术指标纯函数库。

设计原则：
- 所有函数都是纯函数（输入 DataFrame，输出 Series），无副作用
- 没有策略逻辑，只有指标计算
- 可独立测试，不依赖任何策略类

包含指标：
- true_range:        真实波幅（TR）
- atr_wilder:        Wilder 平滑 ATR（即海龟交易中的 "N"）
- donchian_channel:  唐奇安通道（N日最高/最低）

【ATR 说明】
海龟交易中用 "N" 表示 ATR，计算方式为 Wilder 平滑 EMA：
    N_today = (19/20) × N_yesterday + (1/20) × TR_today
等价于 EWM with alpha = 1/20，adjust=False
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def true_range(df: pd.DataFrame) -> pd.Series:
    """
    计算真实波幅（True Range）。

    True Range = max of:
        1. 当日 High - 当日 Low（当日振幅）
        2. |当日 High - 昨日 Close|（向上跳空）
        3. |当日 Low  - 昨日 Close|（向下跳空）

    第一行没有昨日收盘价，TR = High - Low。

    参数：
        df: 含 high / low / close 列的 OHLCV DataFrame

    返回：
        pd.Series（与 df 同索引）
    """
    prev_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return tr


def atr_wilder(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Wilder 平滑 ATR，即海龟法则中的 N。

    使用指数加权移动平均（alpha = 1/period）：
        N_t = (1 - 1/period) × N_{t-1} + (1/period) × TR_t

    参数：
        df:     含 high / low / close 的 DataFrame
        period: ATR 平滑周期（默认 20）

    返回：
        pd.Series，前 period-1 行为 NaN（指标预热期）
    """
    tr = true_range(df)
    # min_periods=period 确保前 period-1 行输出 NaN，避免不稳定的早期值
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def donchian_channel(
    df: pd.DataFrame,
    period: int,
    shift: bool = True,
) -> tuple[pd.Series, pd.Series]:
    """
    唐奇安通道（Donchian Channel）。

    上轨 = N日最高价的最高值
    下轨 = N日最低价的最低值

    参数：
        df:     含 high / low 的 DataFrame
        period: 通道周期
        shift:  True（默认）= 结果 shift(1)，用昨天的通道决定今天的信号，
                              防止 look-ahead bias；
                False = 不 shift（仅用于指标展示，不用于信号生成）

    返回：
        (upper, lower) —— 两个 pd.Series
        - upper: 做多突破水平（价格超过此值 = 入场信号）
        - lower: 做多退出水平（价格跌破此值 = 出场信号）
    """
    upper = df["high"].rolling(period).max()
    lower = df["low"].rolling(period).min()

    if shift:
        upper = upper.shift(1)
        lower = lower.shift(1)

    return upper, lower


def add_indicators(
    df: pd.DataFrame,
    atr_period: int = 20,
    entry_period: int = 20,
    exit_period: int = 10,
) -> pd.DataFrame:
    """
    便捷函数：一次性向 DataFrame 添加海龟策略所需的全部指标列。

    新增列：
        atr:            Wilder ATR（N）
        entry_channel:  入场通道上轨（shift=True）
        exit_channel:   出场通道下轨（shift=True）
        tr:             原始真实波幅（调试用）

    参数：
        df:            OHLCV DataFrame
        atr_period:    ATR 周期（默认 20）
        entry_period:  入场通道周期（默认 20）
        exit_period:   出场通道周期（默认 10）

    返回：
        添加了指标列的新 DataFrame（不修改原始数据）
    """
    result = df.copy()
    result["tr"] = true_range(df)
    result["atr"] = atr_wilder(df, atr_period)

    upper, _ = donchian_channel(df, entry_period, shift=True)
    _, lower = donchian_channel(df, exit_period, shift=True)
    result["entry_channel"] = upper
    result["exit_channel"] = lower

    return result
