# TurtleQuant

**AI-Enhanced Quantitative Research Workflow**

基于《海龟交易法则》的多标的回测 & AI 研究报告系统。

---

## 项目结构

```
turtle_quant/
├── data/               # 数据层：加载、清洗、对齐
│   ├── loaders/        # 数据加载器（CSV / API 接口）
│   ├── sample/         # 示例 ETF 数据（CSV）
│   ├── raw/            # 原始数据（gitignore）
│   └── processed/      # 处理后数据（gitignore）
├── strategies/         # 策略层：海龟 + 可扩展框架
├── backtest/           # 回测引擎：单标的 + 组合
├── analytics/          # 分析层：风险收益指标 + 可视化
├── allocation/         # 资产配置：等权 / 风险平价
├── ai_reports/         # AI 报告：Claude API 集成
├── config/             # 配置系统：YAML + Pydantic
├── outputs/            # 输出：图表 / CSV / Excel / 报告
├── notebooks/          # Jupyter 研究笔记本
├── tests/              # 单元测试
├── app/                # Streamlit 仪表盘（Phase 6）
└── cli.py              # 命令行入口
```

## 快速开始

### 1. 安装依赖

```bash
cd turtle_quant
pip install -r requirements.txt
```

### 2. 生成示例数据

```bash
python3 data/sample/generate_sample_data.py
```

### 3. 查看配置

```bash
python3 cli.py config show
```

### 4. 查看可用数据

```bash
python3 cli.py data list
python3 cli.py data inspect 510300
```

### 5. 运行测试

```bash
cd turtle_quant
python3 -m pytest tests/ -v
```

## 开发阶段

| Phase | 内容 | 状态 |
|-------|------|------|
| Phase 1 | 产品规格 | ✅ 完成 |
| Phase 2 | 项目骨架 + 数据层 | ✅ 完成 |
| Phase 3 | 策略层（海龟交易） | 🔲 待开发 |
| Phase 4 | 回测引擎 | 🔲 待开发 |
| Phase 5 | 分析 + AI 报告 | 🔲 待开发 |
| Phase 6 | Streamlit Dashboard | 🔲 待开发 |

## 数据格式规范

所有数据 CSV 必须遵循以下格式：

```csv
date,open,high,low,close,volume
2020-01-02,3.510,3.547,3.482,3.521,258746300
2020-01-03,3.518,3.562,3.501,3.489,289412100
```

- `date`: `YYYY-MM-DD`，作为 index
- 价格：复权后浮点数
- `volume`：整数（可选）

## 默认参数

| 参数 | 值 |
|------|----|
| 初始资金 | 1,000,000 RMB |
| 双边交易成本 | 0.3% |
| System 1 入场 | 20日最高突破 |
| System 1 出场 | 10日最低跌破 |
| System 2 入场 | 55日最高突破 |
| System 2 出场 | 20日最低跌破 |
| ATR 周期 | 20日 |
| 每 Unit 风险 | 账户净值 1% |
| 最大 Units | 4 |
| 止损距离 | 2N |
