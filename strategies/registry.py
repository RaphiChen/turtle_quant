"""
strategies/registry.py
-----------------------
策略注册表。

作用：
- 统一管理所有可用策略
- 按名称动态实例化策略（方便 CLI / YAML 配置驱动）

使用示例：
    registry = StrategyRegistry()
    strategy = registry.get("turtle", config=my_config)
"""

from __future__ import annotations
from typing import Type
from config.models import StrategyConfig
from strategies.base import BaseStrategy


class StrategyRegistry:
    _registry: dict[str, Type[BaseStrategy]] = {}

    @classmethod
    def register(cls, name: str):
        """装饰器：注册策略类"""
        def decorator(strategy_cls: Type[BaseStrategy]):
            cls._registry[name] = strategy_cls
            strategy_cls.name = name
            return strategy_cls
        return decorator

    @classmethod
    def get(cls, name: str, config: StrategyConfig) -> BaseStrategy:
        """按名称获取策略实例"""
        if name not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(f"未知策略: '{name}'，可用策略: {available}")
        return cls._registry[name](config)

    @classmethod
    def list_strategies(cls) -> list[str]:
        """列出所有已注册策略"""
        return list(cls._registry.keys())
