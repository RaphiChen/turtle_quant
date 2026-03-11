"""
config/models.py
----------------
Pydantic 配置模型，负责：
1. 从 YAML 加载配置并做类型验证
2. 提供合理的默认值
3. 作为整个系统的配置数据契约

设计原则：
- 所有配置通过这里统一管理，避免散落的 magic number
- Pydantic 自动做类型检查，配置错误早发现
"""

from __future__ import annotations
from typing import Literal, Optional
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


# ============================================================
# 子配置模型
# ============================================================

class BacktestConfig(BaseModel):
    initial_capital: float = Field(default=1_000_000.0, gt=0, description="初始资金（人民币）")
    commission_rate: float = Field(default=0.003, ge=0, le=0.05, description="双边总交易成本")

    @property
    def one_side_commission(self) -> float:
        """单边手续费 = 双边成本 / 2"""
        return self.commission_rate / 2


class StrategyConfig(BaseModel):
    name: str = Field(default="turtle", description="策略名称")
    system: Literal[1, 2] = Field(default=1, description="海龟 System 1 或 System 2")

    # System 1 参数
    s1_entry_period: int = Field(default=20, gt=1, description="System 1 入场周期")
    s1_exit_period: int = Field(default=10, gt=1, description="System 1 出场周期")

    # System 2 参数
    s2_entry_period: int = Field(default=55, gt=1, description="System 2 入场周期")
    s2_exit_period: int = Field(default=20, gt=1, description="System 2 出场周期")

    # ATR & 仓位管理
    atr_period: int = Field(default=20, gt=1, description="ATR 计算周期（N）")
    risk_per_unit: float = Field(default=0.01, gt=0, le=0.1, description="每 Unit 账户净值风险比例")
    max_units: int = Field(default=4, ge=1, le=10, description="最多仓位 Unit 数")
    add_unit_atr: float = Field(default=0.5, gt=0, description="加仓间距（N 的倍数）")
    stop_loss_atr: float = Field(default=2.0, gt=0, description="止损距离（N 的倍数）")

    # System 1 过滤器（原版海龟规则）
    # True: 若上次 S1 突破为盈利交易，跳过本次 S1 入场信号
    # False: 每次突破都入场（更简单，适合教学和单标的研究）
    use_s1_filter: bool = Field(default=False, description="是否启用 System 1 盈利过滤器")

    @property
    def entry_period(self) -> int:
        """根据 system 返回当前入场周期"""
        return self.s1_entry_period if self.system == 1 else self.s2_entry_period

    @property
    def exit_period(self) -> int:
        """根据 system 返回当前出场周期"""
        return self.s1_exit_period if self.system == 1 else self.s2_exit_period


class DataConfig(BaseModel):
    data_dir: str = Field(default="data/sample", description="数据目录")
    date_column: str = Field(default="date")
    date_format: str = Field(default="%Y-%m-%d")
    price_columns: list[str] = Field(default=["open", "high", "low", "close"])
    volume_column: str = Field(default="volume")
    fill_method: Literal["ffill", "bfill", "zero", "none"] = Field(default="ffill")


class OutputConfig(BaseModel):
    output_dir: str = Field(default="outputs")
    export_trade_log: bool = Field(default=True)
    export_daily_pnl: bool = Field(default=True)
    export_metrics: bool = Field(default=True)
    save_charts: bool = Field(default=True)
    chart_format: Literal["png", "pdf", "svg"] = Field(default="png")
    generate_ai_report: bool = Field(default=False)


class AIConfig(BaseModel):
    model: str = Field(default="claude-sonnet-4-6")
    max_tokens: int = Field(default=2048, gt=0)
    language: Literal["chinese", "english"] = Field(default="chinese")


# ============================================================
# 主配置模型
# ============================================================

class TurtleQuantConfig(BaseModel):
    """
    系统总配置。
    使用方式：
        config = TurtleQuantConfig.from_yaml("config/default.yaml")
    """
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    ai: AIConfig = Field(default_factory=AIConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "TurtleQuantConfig":
        """从 YAML 文件加载配置"""
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"配置文件不存在: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        return cls.model_validate(raw)

    @classmethod
    def default(cls) -> "TurtleQuantConfig":
        """返回全默认配置（无需 YAML 文件）"""
        return cls()

    def summary(self) -> str:
        """输出配置摘要，便于日志记录"""
        lines = [
            "=" * 50,
            "TurtleQuant 配置摘要",
            "=" * 50,
            f"  初始资金:       {self.backtest.initial_capital:>15,.0f} RMB",
            f"  双边交易成本:   {self.backtest.commission_rate * 100:.2f}%",
            f"  策略:           {self.strategy.name} System {self.strategy.system}",
            f"  入场周期:       {self.strategy.entry_period} 日",
            f"  出场周期:       {self.strategy.exit_period} 日",
            f"  ATR 周期:       {self.strategy.atr_period} 日",
            f"  每 Unit 风险:   {self.strategy.risk_per_unit * 100:.1f}%",
            f"  最大 Units:     {self.strategy.max_units}",
            f"  止损 ATR 倍数:  {self.strategy.stop_loss_atr}N",
            "=" * 50,
        ]
        return "\n".join(lines)
