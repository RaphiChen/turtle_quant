"""
data/sample/generate_sample_data.py
------------------------------------
生成用于测试的模拟 ETF 日线数据。

生成逻辑：
- 使用 GBM（几何布朗运动）模拟价格序列，确保价格合理
- 模拟两只 ETF：沪深300（510300）和 创业板（159949）
- 时间范围：2018-01-01 到 2023-12-31（约 5 年）
- 数据故意加入若干缺失日期，用于测试数据清洗模块

运行：
    python data/sample/generate_sample_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path


def simulate_ohlcv(
    start_price: float,
    n_days: int,
    annual_return: float = 0.08,
    annual_vol: float = 0.20,
    seed: int = 42,
) -> pd.DataFrame:
    """
    使用 GBM 生成 OHLCV 日线数据。

    参数：
        start_price:    起始收盘价
        n_days:         生成天数
        annual_return:  年化预期收益率
        annual_vol:     年化波动率
        seed:           随机种子，保证可复现

    返回：
        DataFrame，列：open, high, low, close, volume
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 252  # 日度时间步长

    # 生成日收益率序列（对数正态）
    daily_mu = (annual_return - 0.5 * annual_vol ** 2) * dt
    daily_sigma = annual_vol * np.sqrt(dt)
    log_returns = rng.normal(daily_mu, daily_sigma, n_days)

    # 收盘价序列
    closes = start_price * np.exp(np.cumsum(log_returns))
    closes = np.insert(closes, 0, start_price)[:-1]  # 第一天 = start_price

    # 模拟 OHLC
    # 日内振幅约为 ATR 的 ±0.5%~1.5%
    intraday_vol = rng.uniform(0.005, 0.015, n_days)

    opens = closes * (1 + rng.normal(0, 0.003, n_days))
    highs = np.maximum(opens, closes) * (1 + intraday_vol)
    lows = np.minimum(opens, closes) * (1 - intraday_vol)

    # 确保 high >= max(open, close)，low <= min(open, close)
    highs = np.maximum(highs, np.maximum(opens, closes))
    lows = np.minimum(lows, np.minimum(opens, closes))

    # 成交量（均值 1 亿，对数正态分布）
    volumes = rng.lognormal(mean=18.4, sigma=0.5, size=n_days).astype(int)

    return pd.DataFrame({
        "open": np.round(opens, 3),
        "high": np.round(highs, 3),
        "low": np.round(lows, 3),
        "close": np.round(closes, 3),
        "volume": volumes,
    })


def generate_trading_dates(start: str, end: str) -> pd.DatetimeIndex:
    """生成交易日序列（排除周末，简化版不排除节假日）"""
    all_dates = pd.date_range(start=start, end=end, freq="B")  # B = business days
    return all_dates


def save_sample_etf(
    ticker: str,
    start_price: float,
    annual_return: float,
    annual_vol: float,
    seed: int,
    output_dir: Path,
    inject_missing: bool = True,
) -> None:
    """生成并保存单只 ETF 的示例数据"""
    dates = generate_trading_dates("2018-01-01", "2023-12-31")
    n_days = len(dates)

    df = simulate_ohlcv(
        start_price=start_price,
        n_days=n_days,
        annual_return=annual_return,
        annual_vol=annual_vol,
        seed=seed,
    )
    df.index = dates
    df.index.name = "date"

    # 故意注入少量缺失行（约 0.5% 数据），用于测试数据清洗
    if inject_missing:
        rng = np.random.default_rng(seed + 100)
        drop_idx = rng.choice(len(df), size=max(1, len(df) // 200), replace=False)
        df = df.drop(df.index[drop_idx])

    output_path = output_dir / f"sample_{ticker}.csv"
    df.to_csv(output_path)
    print(f"  已生成: {output_path}  ({len(df)} 行)")


def main():
    output_dir = Path(__file__).parent
    print("生成示例 ETF 数据...")

    # 沪深300 ETF（510300）：稳健型，低波动
    save_sample_etf(
        ticker="510300",
        start_price=3.50,
        annual_return=0.07,
        annual_vol=0.18,
        seed=42,
        output_dir=output_dir,
    )

    # 创业板 ETF（159949）：成长型，高波动
    save_sample_etf(
        ticker="159949",
        start_price=1.80,
        annual_return=0.10,
        annual_vol=0.30,
        seed=99,
        output_dir=output_dir,
    )

    # 中证500 ETF（510500）：中盘型
    save_sample_etf(
        ticker="510500",
        start_price=5.20,
        annual_return=0.06,
        annual_vol=0.22,
        seed=7,
        output_dir=output_dir,
    )

    print("\n数据格式说明：")
    print("  列名: date, open, high, low, close, volume")
    print("  date: YYYY-MM-DD 格式，为 index")
    print("  价格: 复权后单位净值/价格（人民币）")
    print("  volume: 日成交量（股）")
    print("\n完成！")


if __name__ == "__main__":
    main()
