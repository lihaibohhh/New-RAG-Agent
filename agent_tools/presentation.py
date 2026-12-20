"""具体工具适配器的默认展示元数据。"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping


TOOL_PROGRESS_LABELS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "search_knowledge_base": (
            "正在搜索全库报告……",
            "全库搜索完成，正在分析结果……",
        ),
        "search_document_knowledge": (
            "正在指定文档范围内搜索……",
            "限定范围搜索完成，正在分析结果……",
        ),
        "read_internal_evidence": (
            "正在读取页面或图表证据……",
            "证据读取完成，正在核对内容……",
        ),
        "search": (
            "正在搜索公开信息……",
            "公开信息搜索完成，正在分析结果……",
        ),
        "make_excel_table": (
            "正在生成 Excel 文件……",
            "Excel 文件生成完成，正在整理回答……",
        ),
        "docx_tool": (
            "正在生成 Word 报告……",
            "Word 报告生成完成，正在整理回答……",
        ),
        "md_tool": (
            "正在生成 Markdown 文档……",
            "Markdown 文档生成完成，正在整理回答……",
        ),
        "sql_tool": (
            "正在查询结构化财务数据……",
            "财务数据查询完成，正在分析结果……",
        ),
    }
)


__all__ = ["TOOL_PROGRESS_LABELS"]
