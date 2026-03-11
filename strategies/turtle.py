"""
strategies/turtle.py
---------------------
海龟交易策略（Turtle Trading Strategy）完整实现。

【规则速记】
┌─────────────────────────────────────────────────┐
│              海龟交易法则核心规则                 │
├─────────────┬───────────────────────────────────┤
│ System 1    │ 20日高点突破入场，10日低点跌破出场  │
│ System 2    │ 55日高点突破入场，20日低点跌破出场  │
├─────────────┴───────────────────────────────────┤
│ N（ATR）    │ 20日 Wilder 平滑真实波幅           │
│ Unit 大小   │ 账户净值 × 1% ÷ N（每 Unit 风险）  │
│ 止损        │ 入场价 - 2N                        │
│ 加仓        │ 每涨 0.5N 加 1 Unit，最多 4 Units  │
│ 止损更新    │ 加仓后止损统一提升到新 Unit 止损位  │
└─────────────────────────────────────────────────┘

【重要说明：generate_signals 的输出】
本模块只生成"信号"，不计算实际股数（因为股数依赖实时净值，在回测引擎中计算）。
信号格式：
    signal       : 0=无操作, 1=新开多仓, 2=加1Unit, -1=平全仓（止损/通道出场）
    units        : 该信号执行后的持仓 Unit 数
    stop_price   : 该信号执行后的止损价（空仓时为 NaN）
    entry_channel: 当日入场通道上轨（用于回测引擎计算交易价格参考）
    exit_channel : 当日出场通道下轨

【Look-ahead bias 防控】
entry_channel 和 exit_channel 都是昨日数据（shift=1），
即：今天收盘价 > 昨天的20日高点 → 触发入场信号，今天收盘价执行。
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from config.models import StrategyConfig
from strategies.base import BaseStrategy
from strategies.registry import StrategyRegistry
from strategies.indicators import add_indicators


@StrategyRegistry.register("turtle")
class TurtleStrategy(BaseStrategy):
    """
    海龟交易策略。

    使用示例：
        from config.models import StrategyConfig
        from strategies.turtle import TurtleStrategy

        cfg = StrategyConfig(system=1)
        strategy = TurtleStrategy(cfg)
        signals_df = strategy.generate_signals(ohlcv_df)
    """

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        主入口：生成完整信号 DataFrame。

        步骤：
            1. 添加技术指标（ATR、唐奇安通道）
            2. 运行有状态信号循环（State Machine）
            3. 返回原始数据 + 指标 + 信号的合并 DataFrame
        """
        cfg = self.config

        # Step 1: 计算指标（在原 df 上添加列）
        df = add_indicators(
            data,
            atr_period=cfg.atr_period,
            entry_period=cfg.entry_period,
            exit_period=cfg.exit_period,
        )

        # Step 2: 运行状态机信号循环
        signal_dict = self._run_signal_loop(df, cfg)

        # Step 3: 写回信号列
        df["signal"] = signal_dict["signal"]
        df["units"] = signal_dict["units"]
        df["stop_price"] = signal_dict["stop_price"]

        return df

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    @staticmethod
    def _run_signal_loop(
        df: pd.DataFrame,
        cfg: StrategyConfig,
    ) -> dict[str, np.ndarray]:
        """
        有状态信号生成核心循环。

        为什么用循环而不是向量化：
            海龟策略的仓位状态（units、stop_price、上次盈亏）
            影响当前信号，形成时间依赖，无法纯向量化。

        状态变量：
            in_position           : 是否持仓
            units                 : 当前持仓 Unit 数
            unit_entries          : 每个 Unit 的入场价列表
            stop_price            : 当前统一止损价
            last_s1_was_winner    : 上次 S1 交易是否盈利（S1 过滤器）

        信号值含义：
             0: 无操作（持仓观望或空仓等待）
             1: 新开多仓（建仓第 1 个 Unit）
             2: 加仓（再加 1 个 Unit）
            -1: 平仓（止损触发 或 通道出场）
        """
        n = len(df)

        # 输出数组，预分配提升性能
        signal_arr    = np.zeros(n, dtype=np.int8)
        units_arr     = np.zeros(n, dtype=np.int8)
        stop_arr      = np.full(n, np.nan, dtype=np.float64)

        # ---- 状态初始化 ----
        in_position         = False
        units               = 0
        unit_entries: list[float] = []   # 每 Unit 的入场价格（按顺序）
        stop_price          = np.nan
        last_s1_was_winner  = False      # 用于 S1 过滤器

        # 快捷引用配置（减少属性查找开销）
        max_units       = cfg.max_units
        add_unit_atr    = cfg.add_unit_atr
        stop_loss_atr   = cfg.stop_loss_atr
        use_s1_filter   = cfg.use_s1_filter

        for i in range(n):
            atr        = df["atr"].iloc[i]
            entry_ch   = df["entry_channel"].iloc[i]
            exit_ch    = df["exit_channel"].iloc[i]
            today_high = df["high"].iloc[i]
            today_low  = df["low"].iloc[i]
            today_close= df["close"].iloc[i]

            # 指标预热期（NaN），跳过
            if np.isnan(atr) or np.isnan(entry_ch) or np.isnan(exit_ch):
                continue

            # =============================================
            # 分支 A：持仓状态 → 检查出场/加仓
            # =============================================
            if in_position:

                # A-1: 止损出场（优先级最高）
                # 用 today_low 判断是否触及止损位
                if today_low <= stop_price:
                    signal_arr[i] = -1

                    # 记录本次交易盈亏（用于 S1 过滤器）
                    # 判断：止损价 > 第一 Unit 入场价 → 盈利离场
                    if cfg.system == 1 and unit_entries:
                        last_s1_was_winner = stop_price > unit_entries[0]

                    # 重置状态
                    in_position  = False
                    units        = 0
                    unit_entries = []
                    stop_price   = np.nan

                # A-2: 通道出场（收盘价跌破出场通道下轨）
                elif today_close <= exit_ch:
                    signal_arr[i] = -1

                    if cfg.system == 1 and unit_entries:
                        last_s1_was_winner = today_close > unit_entries[0]

                    in_position  = False
                    units        = 0
                    unit_entries = []
                    stop_price   = np.nan

                # A-3: 加仓（Pyramid）
                # 条件：尚未达到最大 Units，且价格超过上次入场价 + 0.5N
                elif units < max_units:
                    last_entry   = unit_entries[-1]
                    add_trigger  = last_entry + add_unit_atr * atr

                    if today_close >= add_trigger:
                        signal_arr[i] = 2            # 加 1 Unit
                        units        += 1
                        new_entry     = today_close
                        unit_entries.append(new_entry)

                        # 止损统一更新到最新 Unit 止损位
                        # 原则：所有持仓共用同一止损，随加仓上移
                        stop_price    = new_entry - stop_loss_atr * atr

            # =============================================
            # 分支 B：空仓状态 → 检查入场
            # =============================================
            else:
                # S1 过滤器：若上次 S1 交易盈利，跳过本次 S1 信号
                skip_entry = (
                    use_s1_filter
                    and cfg.system == 1
                    and last_s1_was_winner
                )

                # 入场条件：今日收盘价突破入场通道上轨
                # 注意：entry_channel 已 shift(1)，即为昨日 N 日最高价
                if not skip_entry and today_close >= entry_ch:
                    signal_arr[i] = 1                # 新开仓
                    in_position   = True
                    units         = 1
                    unit_entries  = [today_close]
                    stop_price    = today_close - stop_loss_atr * atr
                    last_s1_was_winner = False        # 新建仓，重置过滤器

            # ---- 记录当前状态到输出数组 ----
            units_arr[i] = units
            stop_arr[i]  = stop_price if in_position else np.nan

        return {
            "signal":      signal_arr,
            "units":       units_arr,
            "stop_price":  stop_arr,
        }

    # ------------------------------------------------------------------
    # 工具方法（供外部调试用）
    # ------------------------------------------------------------------

    def describe(self) -> str:
        """返回策略描述字符串"""
        cfg = self.config
        return (
            f"TurtleStrategy | System {cfg.system}\n"
            f"  入场: {cfg.entry_period}日最高突破\n"
            f"  出场: {cfg.exit_period}日最低跌破\n"
            f"  ATR 周期: {cfg.atr_period}\n"
            f"  每 Unit 风险: {cfg.risk_per_unit * 100:.1f}%\n"
            f"  最大 Units: {cfg.max_units}\n"
            f"  加仓间距: {cfg.add_unit_atr}N\n"
            f"  止损: {cfg.stop_loss_atr}N\n"
            f"  S1 过滤器: {'开启' if cfg.use_s1_filter else '关闭'}"
        )
