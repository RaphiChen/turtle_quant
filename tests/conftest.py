"""
tests/conftest.py
------------------
pytest 全局 fixtures。

提供：
- 标准化测试数据（不依赖文件，直接构造 DataFrame）
- 默认配置对象
"""

import pytest
import pandas as pd
import numpy as np
from config.models import TurtleQuantConfig, StrategyConfig, BacktestConfig


@pytest.fixture
def sample_ohlcv():
    """
    生成 300 天的标准 OHLCV 测试数据。
    价格序列经过精心设计，包含明显的趋势，用于触发海龟策略信号。
    """
    np.random.seed(42)
    n = 300
    dates = pd.date_range("2022-01-01", periods=n, freq="B")

    # 设计一段先上涨后下跌的价格序列
    trend = np.concatenate([
        np.linspace(100, 140, 150),   # 上涨段
        np.linspace(140, 110, 150),   # 下跌段
    ])
    noise = np.random.normal(0, 0.5, n)
    closes = trend + noise

    opens = closes * (1 + np.random.normal(0, 0.002, n))
    highs = np.maximum(opens, closes) * (1 + np.random.uniform(0.003, 0.012, n))
    lows = np.minimum(opens, closes) * (1 - np.random.uniform(0.003, 0.012, n))
    volumes = np.random.randint(1_000_000, 10_000_000, n)

    df = pd.DataFrame({
        "open": np.round(opens, 3),
        "high": np.round(highs, 3),
        "low": np.round(lows, 3),
        "close": np.round(closes, 3),
        "volume": volumes,
    }, index=dates)
    df.index.name = "date"
    return df


@pytest.fixture
def default_config():
    """返回全默认配置"""
    return TurtleQuantConfig.default()


@pytest.fixture
def strategy_config():
    """返回默认策略配置"""
    return StrategyConfig()


@pytest.fixture
def backtest_config():
    """返回默认回测配置"""
    return BacktestConfig()
