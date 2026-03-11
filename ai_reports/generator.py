"""
ai_reports/generator.py
------------------------
AI 研究报告生成器。

两种运行模式：
    Mode A（有 API Key）：
        调用 Claude API，基于回测数据生成完整自然语言分析报告。
        输出：填充了 AI 内容的完整 Markdown 文件。

    Mode B（无 API Key）：
        使用模板直接填充数据，生成结构化 Markdown 报告。
        输出：含所有指标数据的 Markdown，分析段落提示手动填写。

设置 API Key：
    export ANTHROPIC_API_KEY="your-key-here"
    或在 .env 文件中设置（推荐用 python-dotenv）

使用示例：
    from ai_reports.generator import ReportGenerator
    from analytics.metrics import compute_extended_metrics

    metrics = compute_extended_metrics(result)
    gen = ReportGenerator()
    report_path = gen.generate(metrics, output_dir="outputs/reports")
"""

from __future__ import annotations
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from analytics.metrics import compute_extended_metrics, metrics_to_report_string
from backtest.result import BacktestResult


# 模板文件路径
_TEMPLATE_PATH  = Path(__file__).parent / "templates" / "report_template.md"
_PROMPT_PATH    = Path(__file__).parent / "prompts"    / "backtest_analysis.txt"

# 无 AI 时各章节的占位文本
_PLACEHOLDER = "> *（需要 ANTHROPIC_API_KEY 以生成 AI 分析内容，或手动在此处填写分析。）*"


class ReportGenerator:
    """
    AI 研究报告生成器。

    自动检测 ANTHROPIC_API_KEY 并选择运行模式：
        有 Key → Claude API 生成分析内容
        无 Key → 模板填充模式（仍输出完整数据表）
    """

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model   = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        self.use_ai  = bool(self.api_key)

        if self.use_ai:
            print(f"  [AI 报告] 使用 Claude API（{self.model}）生成分析...")
        else:
            print("  [AI 报告] 未检测到 ANTHROPIC_API_KEY，使用模板模式生成报告")

    def generate(
        self,
        result: BacktestResult,
        output_dir: str | Path = "outputs/reports",
        chart_paths: Optional[dict[str, Path]] = None,
    ) -> Path:
        """
        生成完整 Markdown 研究报告并保存到文件。

        参数：
            result:      BacktestResult 对象
            output_dir:  报告保存目录
            chart_paths: {图表名: 文件路径} 字典（可选，用于在报告中嵌入图片）

        返回：
            报告文件路径
        """
        metrics = compute_extended_metrics(result)

        if self.use_ai:
            report_content = self._generate_with_ai(metrics)
        else:
            report_content = self._generate_from_template(metrics)

        # 如果提供了图表路径，在报告中嵌入图片引用
        if chart_paths:
            report_content = self._embed_chart_references(
                report_content, chart_paths, result.ticker
            )

        # 保存文件
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{result.ticker}_report_{ts}.md"
        report_path = out / filename

        report_path.write_text(report_content, encoding="utf-8")
        print(f"  [AI 报告] 已保存 → {report_path}")

        return report_path

    # ------------------------------------------------------------------
    # Mode A：Claude API 生成
    # ------------------------------------------------------------------

    def _generate_with_ai(self, metrics: dict) -> str:
        """调用 Claude API 生成自然语言分析"""
        try:
            import anthropic
        except ImportError:
            print("  [警告] anthropic 包未安装，回退到模板模式")
            return self._generate_from_template(metrics)

        prompt_template = _PROMPT_PATH.read_text(encoding="utf-8")
        metrics_str = metrics_to_report_string(metrics)

        prompt = prompt_template.format(
            metrics_string    = metrics_str,
            max_drawdown_pct  = metrics.get("max_drawdown_pct", "N/A"),
            win_rate_pct      = metrics.get("win_rate_pct", "N/A"),
            profit_factor     = metrics.get("profit_factor", "N/A"),
            sharpe_ratio      = metrics.get("sharpe_ratio", "N/A"),
        )

        client = anthropic.Anthropic(api_key=self.api_key)
        message = client.messages.create(
            model      = self.model,
            max_tokens = 3000,
            messages   = [{"role": "user", "content": prompt}],
        )
        ai_content = message.content[0].text

        # 把 AI 内容与数据表格合并
        return self._merge_ai_with_template(metrics, ai_content)

    def _merge_ai_with_template(self, metrics: dict, ai_content: str) -> str:
        """
        将 AI 生成的章节内容填入模板的占位符。
        AI 应该按 ## 章节输出，我们提取各章节并填入。
        """
        # 提取 AI 内容中的各章节
        sections = _extract_sections(ai_content)

        return self._generate_from_template(
            metrics,
            section_returns      = sections.get("收益分析", _PLACEHOLDER),
            section_risk         = sections.get("风险分析", _PLACEHOLDER),
            section_performance  = sections.get("策略表现评估", _PLACEHOLDER),
            section_limitations  = sections.get("局限性与风险提示", _PLACEHOLDER),
            section_improvements = sections.get("改进建议", _PLACEHOLDER),
            section_conclusion   = sections.get("结论", _PLACEHOLDER),
        )

    # ------------------------------------------------------------------
    # Mode B：模板填充生成
    # ------------------------------------------------------------------

    def _generate_from_template(
        self,
        metrics: dict,
        section_returns:      str = _PLACEHOLDER,
        section_risk:         str = _PLACEHOLDER,
        section_performance:  str = _PLACEHOLDER,
        section_limitations:  str = _PLACEHOLDER,
        section_improvements: str = _PLACEHOLDER,
        section_conclusion:   str = _PLACEHOLDER,
    ) -> str:
        """用数据填充 Markdown 模板"""
        template = _TEMPLATE_PATH.read_text(encoding="utf-8")

        # 安全处理 None 值
        def _fmt(v, fmt="{}", fallback="N/A"):
            if v is None or (isinstance(v, float) and v != v):
                return fallback
            try:
                return fmt.format(v)
            except (ValueError, TypeError):
                return str(v)

        filled = template.format(
            ticker               = metrics.get("ticker", "N/A"),
            system               = metrics.get("system", "?"),
            entry_period         = metrics.get("entry_period", "?"),
            exit_period          = metrics.get("exit_period", "?"),
            generated_at         = datetime.now().strftime("%Y-%m-%d %H:%M"),
            initial_capital      = metrics.get("initial_capital", 0),
            final_value          = metrics.get("final_value", 0),
            total_return_pct     = _fmt(metrics.get("total_return_pct"), "{:.2f}"),
            annualized_return_pct= _fmt(metrics.get("annualized_return_pct"), "{:.2f}"),
            max_drawdown_pct     = _fmt(metrics.get("max_drawdown_pct"), "{:.2f}"),
            annualized_vol_pct   = _fmt(metrics.get("annualized_vol_pct"), "{:.2f}"),
            downside_vol_pct     = _fmt(metrics.get("downside_vol_pct"), "{:.2f}"),
            var_95_pct           = _fmt(metrics.get("var_95_pct"), "{:.4f}"),
            cvar_95_pct          = _fmt(metrics.get("cvar_95_pct"), "{:.4f}"),
            sharpe_ratio         = _fmt(metrics.get("sharpe_ratio"), "{:.4f}"),
            sortino_ratio        = _fmt(metrics.get("sortino_ratio"), "{:.4f}"),
            calmar_ratio         = _fmt(metrics.get("calmar_ratio"), "{:.4f}"),
            recovery_factor      = _fmt(metrics.get("recovery_factor"), "{:.4f}"),
            n_trades             = metrics.get("n_trades", 0),
            win_rate_pct         = _fmt(metrics.get("win_rate_pct"), "{:.2f}"),
            avg_win_rmb          = metrics.get("avg_win_rmb", 0),
            avg_loss_rmb         = metrics.get("avg_loss_rmb", 0),
            profit_factor        = _fmt(metrics.get("profit_factor"), "{:.4f}"),
            max_consec_losses    = metrics.get("max_consec_losses", 0),
            avg_holding_days     = _fmt(metrics.get("avg_holding_days")),
            total_commission_rmb = metrics.get("total_commission_rmb", 0),
            # 章节内容
            section_returns      = section_returns,
            section_risk         = section_risk,
            section_performance  = section_performance,
            section_limitations  = section_limitations,
            section_improvements = section_improvements,
            section_conclusion   = section_conclusion,
        )
        return filled

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def _embed_chart_references(
        content: str,
        chart_paths: dict[str, Path],
        ticker: str,
    ) -> str:
        """在报告末尾的附录前插入图表引用"""
        chart_section = "\n\n## 附录：回测图表\n\n"
        chart_labels = {
            "dashboard":          "综合 Dashboard",
            "equity_curve":       "净值曲线",
            "drawdown":           "回撤图",
            "monthly_heatmap":    "月度收益热力图",
            "trade_distribution": "交易 PnL 分布",
        }
        for name, path in chart_paths.items():
            label = chart_labels.get(name, name)
            # 使用相对路径
            rel = path
            chart_section += f"### {label}\n\n![{label}]({rel})\n\n"

        # 在最后一个附录前插入
        insert_marker = "## 附录：策略参数配置"
        return content.replace(insert_marker, chart_section + insert_marker)


def _extract_sections(ai_text: str) -> dict[str, str]:
    """
    从 AI 输出中提取各 ## 章节内容。
    返回 {章节标题关键词: 章节内容} 字典。
    """
    sections = {}
    # 按 ## 标题分割
    pattern = r"##\s+[一二三四五六七八九十\d]*[、.．\s]*(.+?)\n(.*?)(?=##\s|$)"
    matches = re.findall(pattern, ai_text, re.DOTALL)

    keyword_map = {
        "收益":   "收益分析",
        "风险":   "风险分析",
        "表现":   "策略表现评估",
        "局限":   "局限性与风险提示",
        "提示":   "局限性与风险提示",
        "改进":   "改进建议",
        "建议":   "改进建议",
        "结论":   "结论",
        "摘要":   "执行摘要",
    }

    for title, body in matches:
        title = title.strip()
        body  = body.strip()
        for keyword, section_name in keyword_map.items():
            if keyword in title:
                sections[section_name] = body
                break

    return sections
