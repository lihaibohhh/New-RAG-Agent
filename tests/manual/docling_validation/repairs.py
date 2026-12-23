"""验证入口；保守修复规则由建库模块统一维护。"""
from knowledge.ingestion.infrastructure.parsing.docling_repairs import (
    _area, _intersection, picture_parent_decisions, restore_spanning_matches,
)

__all__ = ["_area", "_intersection", "picture_parent_decisions", "restore_spanning_matches"]
