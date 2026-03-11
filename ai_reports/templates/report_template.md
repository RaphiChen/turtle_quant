# 量化研究报告：海龟交易策略回测分析

**标的：** {ticker}
**策略：** 海龟交易法则 System {system}（入场周期 {entry_period} 日，出场周期 {exit_period} 日）
**生成时间：** {generated_at}

---

## 执行摘要

> *（此处由 AI 生成分析，或手动填写）*

本报告基于模拟数据对 {ticker} 标的运行海龟交易策略 System {system} 的回测结果进行分析。
回测期间总收益率为 **{total_return_pct}%**，年化收益率 **{annualized_return_pct}%**，
最大回撤 **{max_drawdown_pct}%**，夏普比率 **{sharpe_ratio}**。

---

## 一、核心指标汇总

### 收益指标

| 指标 | 数值 |
|------|------|
| 初始资金 | {initial_capital:,} RMB |
| 期末净值 | {final_value:,.2f} RMB |
| 总收益率 | {total_return_pct}% |
| 年化收益率 | {annualized_return_pct}% |

### 风险指标

| 指标 | 数值 |
|------|------|
| 最大回撤 | {max_drawdown_pct}% |
| 年化波动率 | {annualized_vol_pct}% |
| 下行波动率 | {downside_vol_pct}% |
| 日度 VaR (95%) | {var_95_pct}% |
| 日度 CVaR (95%) | {cvar_95_pct}% |

### 风险调整收益

| 指标 | 数值 |
|------|------|
| 夏普比率 | {sharpe_ratio} |
| Sortino 比率 | {sortino_ratio} |
| 卡玛比率 | {calmar_ratio} |
| 恢复因子 | {recovery_factor} |

### 交易统计

| 指标 | 数值 |
|------|------|
| 完整交易次数 | {n_trades} |
| 胜率 | {win_rate_pct}% |
| 平均盈利 | {avg_win_rmb:,.2f} RMB |
| 平均亏损 | {avg_loss_rmb:,.2f} RMB |
| 盈亏因子 | {profit_factor} |
| 最大连续亏损 | {max_consec_losses} 次 |
| 平均持仓天数 | {avg_holding_days} 天 |
| 总手续费 | {total_commission_rmb:,.2f} RMB |

---

## 二、收益分析

{section_returns}

---

## 三、风险分析

{section_risk}

---

## 四、策略表现评估

{section_performance}

---

## 五、局限性与风险提示

{section_limitations}

---

## 六、改进建议

{section_improvements}

---

## 七、结论

{section_conclusion}

---

## 附录：策略参数配置

| 参数 | 数值 |
|------|------|
| 策略 | 海龟交易 System {system} |
| 入场周期 | {entry_period} 日最高突破 |
| 出场周期 | {exit_period} 日最低跌破 |
| ATR 周期 | 20 日 |
| 每 Unit 风险 | 账户净值 1% |
| 最大 Units | 4 |
| 止损倍数 | 2N |
| 加仓间距 | 0.5N |
| 双边交易成本 | 0.3% |

---

*本报告基于历史模拟数据生成，不构成任何投资建议。*
*TurtleQuant — AI-Enhanced Quantitative Research Workflow*
