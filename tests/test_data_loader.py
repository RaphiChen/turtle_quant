"""
tests/test_data_loader.py
--------------------------
测试数据加载器的核心功能。
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

from data.loaders.csv_loader import CSVDataLoader


SAMPLE_DIR = Path(__file__).parent.parent / "data" / "sample"


class TestCSVDataLoader:
    """CSV 数据加载器测试"""

    def test_load_sample_file(self):
        """测试加载示例数据文件"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        df = loader.load("510300")

        assert isinstance(df, pd.DataFrame)
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df.index.name == "date"
        assert len(df) > 0

    def test_required_columns_exist(self):
        """测试必要列是否存在"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        df = loader.load("510300")

        for col in ["open", "high", "low", "close"]:
            assert col in df.columns, f"缺少列: {col}"

    def test_no_duplicate_dates(self):
        """测试无重复日期"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        df = loader.load("510300")
        assert df.index.duplicated().sum() == 0

    def test_dates_sorted(self):
        """测试日期升序排列"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        df = loader.load("510300")
        assert df.index.is_monotonic_increasing

    def test_no_nan_in_price_columns(self):
        """测试清洗后无 NaN"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        df = loader.load("510300")
        for col in ["open", "high", "low", "close"]:
            assert df[col].isna().sum() == 0, f"列 {col} 仍有 NaN"

    def test_high_gte_close(self):
        """测试 high >= close（OHLC 基本约束）"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        df = loader.load("510300")
        assert (df["high"] >= df["close"]).all()

    def test_low_lte_close(self):
        """测试 low <= close"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        df = loader.load("510300")
        assert (df["low"] <= df["close"]).all()

    def test_load_multiple(self):
        """测试批量加载多标的"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        data = loader.load_multiple(["510300", "159949", "510500"])
        assert len(data) == 3
        assert "510300" in data
        assert "159949" in data

    def test_align_dates(self):
        """测试多标的日期对齐后长度一致"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        data = loader.load_multiple(["510300", "159949"], align=True)
        lengths = [len(df) for df in data.values()]
        assert len(set(lengths)) == 1, "对齐后长度不一致"

    def test_file_not_found_raises(self):
        """测试找不到文件时抛出 FileNotFoundError"""
        loader = CSVDataLoader(data_dir=SAMPLE_DIR)
        with pytest.raises(FileNotFoundError):
            loader.load("NONEXISTENT999")

    def test_missing_column_raises(self):
        """测试缺少必要列时抛出 ValueError"""
        # 创建一个缺少 'close' 列的 CSV
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
            f.write("date,open,high,low\n")  # 故意缺少 close
            f.write("2022-01-01,100,105,95\n")
            tmp_path = f.name

        loader = CSVDataLoader()
        with pytest.raises(ValueError, match="缺少必要列"):
            loader.load("test", file_path=tmp_path)


class TestConfigModel:
    """配置模型测试"""

    def test_default_config(self):
        """测试默认配置可正常创建"""
        from config.models import TurtleQuantConfig
        config = TurtleQuantConfig.default()
        assert config.backtest.initial_capital == 1_000_000
        assert config.backtest.commission_rate == 0.003

    def test_load_yaml_config(self):
        """测试从 YAML 加载配置"""
        from config.models import TurtleQuantConfig
        config_path = Path(__file__).parent.parent / "config" / "default.yaml"
        config = TurtleQuantConfig.from_yaml(config_path)
        assert config.strategy.name == "turtle"
        assert config.strategy.s1_entry_period == 20

    def test_one_side_commission(self):
        """测试单边手续费计算"""
        from config.models import BacktestConfig
        cfg = BacktestConfig(commission_rate=0.003)
        assert cfg.one_side_commission == 0.0015

    def test_entry_period_system1(self):
        """测试 System 1 入场周期"""
        from config.models import StrategyConfig
        cfg = StrategyConfig(system=1)
        assert cfg.entry_period == 20

    def test_entry_period_system2(self):
        """测试 System 2 入场周期"""
        from config.models import StrategyConfig
        cfg = StrategyConfig(system=2)
        assert cfg.entry_period == 55

    def test_config_summary(self):
        """测试配置摘要输出"""
        from config.models import TurtleQuantConfig
        config = TurtleQuantConfig.default()
        summary = config.summary()
        assert "TurtleQuant" in summary
        assert "1,000,000" in summary
