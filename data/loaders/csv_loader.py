"""
data/loaders/csv_loader.py
---------------------------
CSV 本地数据加载器。

支持两种使用方式：
    1. 单文件加载（指定完整路径）
    2. 目录自动扫描（指定目录，按 ticker 自动匹配文件名）

文件命名约定（目录模式）：
    {ticker}.csv        -> 如 510300.csv
    sample_{ticker}.csv -> 如 sample_510300.csv（测试数据命名）

使用示例：
    from data.loaders.csv_loader import CSVDataLoader

    loader = CSVDataLoader(data_dir="data/sample")
    df = loader.load("510300")

    # 或直接指定文件
    loader = CSVDataLoader()
    df = loader.load("510300", file_path="data/sample/sample_510300.csv")
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd

from data.loaders.base_loader import BaseDataLoader


class CSVDataLoader(BaseDataLoader):
    """从本地 CSV 文件加载 OHLCV 数据"""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        date_column: str = "date",
        date_format: str | None = None,
    ):
        """
        参数：
            data_dir:     数据目录（目录扫描模式）
            date_column:  CSV 中的日期列名
            date_format:  日期解析格式（None = pandas 自动推断）
        """
        self.data_dir = Path(data_dir) if data_dir else None
        self.date_column = date_column
        self.date_format = date_format

    def _fetch(self, ticker: str, file_path: str | Path | None = None) -> pd.DataFrame:
        """
        加载 CSV 文件。

        查找顺序（当 file_path 未指定时）：
            1. {data_dir}/{ticker}.csv
            2. {data_dir}/sample_{ticker}.csv
            3. {data_dir}/{ticker}_*.csv（模糊匹配）
        """
        path = self._resolve_path(ticker, file_path)

        df = pd.read_csv(
            path,
            parse_dates=[self.date_column],
            index_col=self.date_column,
            date_format=self.date_format,
        )

        print(f"  [CSV] 已加载 {ticker}: {path.name}  ({len(df)} 行, "
              f"{df.index.min().date()} ~ {df.index.max().date()})")
        return df

    def _resolve_path(self, ticker: str, file_path: str | Path | None) -> Path:
        """解析文件路径，找不到则抛出有用的错误信息"""
        if file_path is not None:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"指定的数据文件不存在: {path}")
            return path

        if self.data_dir is None:
            raise ValueError("请指定 data_dir 或 file_path")

        # 按优先级查找
        candidates = [
            self.data_dir / f"{ticker}.csv",
            self.data_dir / f"sample_{ticker}.csv",
        ]
        # 模糊匹配（如 510300_20180101_20231231.csv）
        candidates.extend(self.data_dir.glob(f"*{ticker}*.csv"))

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise FileNotFoundError(
            f"找不到标的 {ticker} 的数据文件\n"
            f"查找目录: {self.data_dir}\n"
            f"尝试过的文件名: {[c.name for c in candidates[:2]]}\n"
            f"请将 CSV 文件命名为 {ticker}.csv 或 sample_{ticker}.csv"
        )

    def load_multiple(
        self,
        tickers: list[str],
        align: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """
        批量加载多标的数据。

        参数：
            tickers:  标的代码列表
            align:    是否对齐时间轴（取交集）

        返回：
            {ticker: DataFrame} 字典
        """
        result = {}
        for ticker in tickers:
            try:
                result[ticker] = self.load(ticker)
            except FileNotFoundError as e:
                print(f"  [警告] {e}")

        if align and len(result) > 1:
            result = self._align_dates(result)

        return result

    @staticmethod
    def _align_dates(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """
        对齐多标的时间轴，取日期交集。

        为什么取交集而不是并集？
        - 海龟策略基于价格比较（而非缺失值填充），用并集会引入 ffill 误差
        - 取交集保证每个交易日都有真实数据
        """
        # 找公共日期
        common_index = None
        for df in data.values():
            if common_index is None:
                common_index = df.index
            else:
                common_index = common_index.intersection(df.index)

        aligned = {ticker: df.loc[common_index] for ticker, df in data.items()}

        dropped = {ticker: len(df) - len(common_index) for ticker, df in data.items()}
        print(f"\n  [对齐] 公共日期: {len(common_index)} 天")
        for ticker, n in dropped.items():
            if n > 0:
                print(f"         {ticker}: 删除 {n} 个不对齐日期")

        return aligned
