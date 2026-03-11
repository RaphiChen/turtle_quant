"""
cli.py
-------
TurtleQuant 命令行入口。

使用示例：
    # 查看帮助
    python cli.py --help

    # 查看配置
    python cli.py config show

    # 查看可用数据
    python cli.py data list

    # （Phase 4+）运行回测
    python cli.py run --ticker 510300 --config config/default.yaml

    # （Phase 4+）运行多标的回测
    python cli.py run --ticker 510300 159949 --config config/default.yaml
"""

import click
from pathlib import Path
from config.models import TurtleQuantConfig


@click.group()
@click.version_option(version="0.1.0", prog_name="TurtleQuant")
def main():
    """
    TurtleQuant — AI 增强型量化研究工具

    基于《海龟交易法则》的多标的回测 & 研究报告系统
    """
    pass


# ============================================================
# config 命令组
# ============================================================

@main.group()
def config():
    """配置管理命令"""
    pass


@config.command("show")
@click.option("--file", "-f", default="config/default.yaml", help="配置文件路径")
def config_show(file: str):
    """显示当前配置"""
    try:
        cfg = TurtleQuantConfig.from_yaml(file)
        click.echo(cfg.summary())
    except FileNotFoundError:
        click.echo(f"[警告] 配置文件不存在: {file}，使用默认配置")
        cfg = TurtleQuantConfig.default()
        click.echo(cfg.summary())


# ============================================================
# data 命令组
# ============================================================

@main.group()
def data():
    """数据管理命令"""
    pass


@data.command("list")
@click.option("--dir", "-d", default="data/sample", help="数据目录")
def data_list(dir: str):
    """列出可用数据文件"""
    data_dir = Path(dir)
    if not data_dir.exists():
        click.echo(f"目录不存在: {data_dir}")
        return

    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        click.echo(f"目录 {data_dir} 中没有 CSV 文件")
        return

    click.echo(f"\n可用数据文件（{data_dir}）：")
    click.echo("-" * 50)
    for f in sorted(csv_files):
        size_kb = f.stat().st_size / 1024
        click.echo(f"  {f.name:<35} {size_kb:>7.1f} KB")
    click.echo(f"\n共 {len(csv_files)} 个文件")


@data.command("inspect")
@click.argument("ticker")
@click.option("--dir", "-d", default="data/sample", help="数据目录")
def data_inspect(ticker: str, dir: str):
    """查看单个标的数据概览"""
    from data.loaders.csv_loader import CSVDataLoader

    loader = CSVDataLoader(data_dir=dir)
    try:
        df = loader.load(ticker)
        click.echo(f"\n{'=' * 50}")
        click.echo(f"  标的: {ticker}")
        click.echo(f"  日期范围: {df.index.min().date()} ~ {df.index.max().date()}")
        click.echo(f"  交易天数: {len(df)}")
        click.echo(f"  收盘价区间: [{df['close'].min():.3f}, {df['close'].max():.3f}]")
        click.echo(f"  最新收盘价: {df['close'].iloc[-1]:.3f}")
        click.echo(f"  NaN 统计: {df.isna().sum().to_dict()}")
        click.echo(f"{'=' * 50}\n")
        click.echo(df.tail(5).to_string())
    except FileNotFoundError as e:
        click.echo(f"错误: {e}")


# ============================================================
# run 命令（Phase 4 实现，当前占位）
# ============================================================

@main.command("run")
@click.option("--ticker", "-t", multiple=True, required=True, help="标的代码（可多个）")
@click.option("--config", "-c", default="config/default.yaml", help="配置文件路径")
@click.option("--data-dir", "-d", default="data/sample", help="数据目录")
@click.option("--output-dir", "-o", default="outputs/exports", help="输出目录")
@click.option("--system", "-s", type=int, default=None, help="海龟 System (1 or 2)")
@click.option("--export/--no-export", default=True, help="是否导出结果文件")
def run_backtest(ticker, config, data_dir, output_dir, system, export):
    """运行回测（单标的或多标的）"""
    from data.loaders.csv_loader import CSVDataLoader
    from strategies.turtle import TurtleStrategy
    from backtest.engine import BacktestEngine
    from backtest.portfolio import PortfolioBacktest

    # 加载配置
    try:
        cfg = TurtleQuantConfig.from_yaml(config)
    except FileNotFoundError:
        cfg = TurtleQuantConfig.default()

    if system:
        cfg.strategy.system = system

    click.echo(cfg.summary())

    # 加载数据
    loader = CSVDataLoader(data_dir=data_dir)
    tickers = list(ticker)

    if len(tickers) == 1:
        # 单标的回测
        t = tickers[0]
        data = loader.load(t)
        strategy = TurtleStrategy(cfg.strategy)
        signals = strategy.generate_signals(data)
        engine = BacktestEngine(cfg)
        result = engine.run(signals, ticker=t)
        click.echo(result.summary())

        if export:
            result.export_csv(output_dir)
            result.export_excel(output_dir)
    else:
        # 多标的组合回测
        data_dict = loader.load_multiple(tickers, align=True)
        strategy = TurtleStrategy(cfg.strategy)
        portfolio = PortfolioBacktest(cfg)
        port_result = portfolio.run(data_dict, strategy)
        click.echo(port_result.summary())

        if export:
            port_result.export_excel(output_dir)


if __name__ == "__main__":
    main()
