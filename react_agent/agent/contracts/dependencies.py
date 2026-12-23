"""Agent 图运行所需能力的显式依赖契约。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Callable, Mapping
from collections.abc import Awaitable, Sequence

from knowledge.contracts import FigureEvidence, StoredChunk, TableEvidence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from react_agent.agent.config import AgentContext
from react_agent.metering import CostEstimator
from react_agent.skills import SkillRegistry


ModelProvider = Callable[[], BaseChatModel]
# 接收命中锚点和图块 ID；等待完成后返回图片证据或 None。
FigureEvidenceLoader = Callable[[str, str], Awaitable[FigureEvidence | None]]


class ToolCapability(str, Enum):
    """Agent 用于制定策略的稳定工具能力，而非具体适配器名称。"""

    KNOWLEDGE_RETRIEVAL = "knowledge_retrieval"
    EVIDENCE_READING = "evidence_reading"
    WEB_SEARCH = "web_search"


@dataclass(frozen=True)
class AgentDependencies:
    """由 Composition Root 提供、由 Agent 图统一消费的运行能力。

    本对象只管理 Agent 执行所需的稳定能力，不负责读取环境变量、选择具体
    基础设施、创建 RAG Runtime 或管理资源生命周期。
    """

    config: AgentContext
    model_provider: ModelProvider
    tools: tuple[BaseTool, ...]
    tool_capabilities: Mapping[str, frozenset[ToolCapability]] | None = None
    skill_registry: SkillRegistry | None = None
    model_ref: str = "unknown"
    cost_estimator: CostEstimator | None = None
    model_context_window_tokens: int | None = None
    reserved_completion_tokens: int = 8192
    chunk_reader: Callable[[list[str]], Awaitable[Sequence[StoredChunk]]] | None = None
    table_reader: Callable[..., Awaitable[Sequence[TableEvidence]]] | None = None
    load_figure_evidence: FigureEvidenceLoader | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config, AgentContext):
            raise TypeError("config 必须是 AgentContext")
        if not callable(self.model_provider):
            raise TypeError("model_provider 必须可调用")
        if not self.model_ref.strip():
            raise ValueError("model_ref 不能为空")
        if self.cost_estimator is not None and not callable(self.cost_estimator):
            raise TypeError("cost_estimator 必须可调用")
        if self.model_context_window_tokens is not None and self.model_context_window_tokens < 1:
            raise ValueError("model_context_window_tokens 必须大于 0")
        if self.reserved_completion_tokens < 1:
            raise ValueError("reserved_completion_tokens 必须大于 0")

        tools = tuple(self.tools)
        names: list[str] = []
        for agent_tool in tools:
            name = str(getattr(agent_tool, "name", "") or "").strip()
            if not name:
                raise ValueError("Agent 工具必须提供非空 name")
            names.append(name)
        duplicate_names = sorted(name for name in set(names) if names.count(name) > 1)
        if duplicate_names:
            raise ValueError("Agent 工具名称不能重复: " + ", ".join(duplicate_names))
        object.__setattr__(self, "tools", tools)
        capabilities: dict[str, frozenset[ToolCapability]] = {}
        for tool_name, raw_capabilities in (self.tool_capabilities or {}).items():
            if tool_name not in names:
                raise ValueError(f"工具能力映射引用了未注册工具: {tool_name}")
            capabilities[tool_name] = frozenset(
                ToolCapability(capability) for capability in raw_capabilities
            )
        object.__setattr__(
            self,
            "tool_capabilities",
            MappingProxyType(capabilities),
        )

    def resolve_model(self) -> BaseChatModel:
        """按需取得由 Runtime 选择的聊天模型。"""
        return self.model_provider()

    def active_tools(self) -> tuple[tuple[BaseTool, ...], frozenset[str]]:
        """返回由 Runtime 注入且受 Agent 总开关控制的工具。"""
        if not self.config.enable_tools:
            return (), frozenset()
        active = self.tools
        return active, frozenset(agent_tool.name for agent_tool in active)

    def tool_names_for(self, capability: ToolCapability) -> frozenset[str]:
        """返回具备指定能力的已注册工具名称。"""
        return frozenset(
            tool_name
            for tool_name, capabilities in self.tool_capabilities.items()
            if capability in capabilities
        )

    def knowledge_tool_names(self) -> frozenset[str]:
        """知识搜索与证据读取共享来源记录和上下文处理，不共享搜索次数。"""
        return self.tool_names_for(ToolCapability.KNOWLEDGE_RETRIEVAL) | self.tool_names_for(
            ToolCapability.EVIDENCE_READING
        )

__all__ = [
    "AgentDependencies",
    "FigureEvidenceLoader",
    "ModelProvider",
    "ToolCapability",
]
