"""
data/loaders/base_loader.py
----------------------------
抽象数据加载器基类。

设计思路：
- 所有数据源（CSV / AkShare / Yahoo）都继承这个基类
- 对外统一返回格式：已清洗、已索引的 DataFrame
- 下游模块（策略/回测）只依赖这个接口，不关心数据来源

数据契约（所有 Loader 必须遵守）：
    返回 DataFrame 格式：
        - index: pd.DatetimeIndex, 名称为 "date"
        - 列: open, high, low, close（必须）, volume（可选）
        - 类型: float64（价格），int64（volume）
        - 已排序：按日期升序
        - 无重复日期
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional
import pandas as pd


class BaseDataLoader(ABC):
    """抽象数据加载器基类"""

    REQUIRED_COLUMNS = ["open", "high", "low", "close"]

    def load(self, ticker: str, **kwargs) -> pd.DataFrame:
        """
        加载并清洗数据，返回标准 DataFrame。

        这是模板方法（Template Method Pattern）：
        - _fetch() 由子类实现（具体数据获取逻辑）
        - _validate() 和 _clean() 由基类统一执行

        参数：
            ticker: 标的代码（如 "510300"）
            **kwargs: 子类特定参数（日期范围等）
        """
        df = self._fetch(ticker, **kwargs)
        self._validate(df, ticker)
        df = self._clean(df)
        return df

    @abstractmethod
    def _fetch(self, ticker: str, **kwargs) -> pd.DataFrame:
        """子类实现：从数据源获取原始数据"""
        raise NotImplementedError

    def _validate(self, df: pd.DataFrame, ticker: str) -> None:
        """检查必要列是否存在"""
        missing = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(
                f"数据缺少必要列: {missing}（标的: {ticker}）\n"
                f"当前列: {list(df.columns)}"
            )
        if df.empty:
            raise ValueError(f"数据为空（标的: {ticker}）")

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        标准清洗流程：
        1. 确保 index 是 DatetimeIndex
        2. 按日期升序排列
        3. 删除完全重复的行
        4. 用 forward fill 填充缺失价格
        5. 确保价格列为 float
        """
        # 确保 DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
            if "date" in df.columns:
                df = df.set_index("date")
            df.index = pd.to_datetime(df.index)
        df.index.name = "date"

        # 排序 + 去重
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="first")]

        # 价格列类型
        for col in self.REQUIRED_COLUMNS:
            df[col] = df[col].astype(float)

        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype(int)

        # Forward fill（处理非交易日产生的空缺）
        df[self.REQUIRED_COLUMNS] = df[self.REQUIRED_COLUMNS].ffill()

        # 删除仍有 NaN 的行（冒头的 NaN 无法 ffill）
        df = df.dropna(subset=self.REQUIRED_COLUMNS)

        return df
