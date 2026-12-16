"""建库 Docling 转换及修复挂接；生产与验证共用，模型保持惰性加载。"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from importlib.metadata import version
import json
import logging
from pathlib import Path
import threading

from .docling_repairs import (
    picture_parent_decisions,
    realign_column_cycles,
    restore_spanning_matches,
)


logger = logging.getLogger(__name__)


class PictureAssociationError(RuntimeError):
    """拆图候选未能唯一对应最终图片；仅此错误允许撤回拆图。"""

    def __init__(self, *, page: int, child_id: int, candidate_count: int) -> None:
        self.page = page
        self.child_id = child_id
        self.candidate_count = candidate_count
        super().__init__(
            f"图片子候选无法唯一关联到最终图片：page={page} child={child_id} matches={candidate_count}"
        )


def _save(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda item: item.tolist(),
        ),
        encoding="utf-8",
    )


def verify_versions() -> dict[str, str]:
    # 这些内部接口仅在以下版本组合中验证，升级后必须重新核对调用契约。
    expected = {"docling-slim": "2.118.0", "docling-ibm-models": "3.13.3"}
    for package, required in expected.items():
        if version(package) != required:
            raise RuntimeError(
                f"{package} 必须为 {required}，实际为 {version(package)}"
            )
    return expected


@contextmanager
def _instrument(mode: str, audit: dict, stages: list | None, *, split_pictures: bool = True):
    verify_versions()
    from docling.models.stages.layout.layout_postprocessing_model import (
        LayoutPostprocessingModel,
    )
    from docling.models.stages.table_structure.table_structure_model import (
        TableStructureModel,
    )
    from docling.utils.layout_postprocessor import LayoutPostprocessor
    from docling_ibm_models.tableformer.data_management.tf_cell_matcher import (
        CellMatcher,
    )

    local = threading.local()
    original_tables = TableStructureModel.predict_tables
    original_match = CellMatcher.match_cells
    original_layout = LayoutPostprocessingModel.postprocess_layout
    original_remove = LayoutPostprocessor._remove_overlapping_clusters

    def tables(self, conversion, pages):
        predictions = []
        for page in pages:
            local.page = page.page_no
            prediction = original_tables(self, conversion, [page])[0]
            if stages is not None:
                stages.append(
                    {
                        "page": page.page_no,
                        "stage": "table_output",
                        "prediction": prediction.model_dump(mode="json"),
                    }
                )
            predictions.append(prediction)
        return predictions

    def match(self, *args, **kwargs):
        result = original_match(self, *args, **kwargs)
        if stages is not None:
            stages.append(
                {
                    "page": local.page,
                    "stage": "initial_matching",
                    "details": deepcopy(result),
                }
            )
        if mode in {"table", "both"}:
            aligned, changes = restore_spanning_matches(result)
            if changes:
                audit["tables"].append(
                    {
                        "page": local.page,
                        "bbox": [v / 2 for v in result["table_bbox"]],
                        "changes": changes,
                    }
                )
            return aligned
        return result

    def layout(self, conversion, pages):
        predictions = []
        for page in pages:
            local.page = page.page_no
            if stages is not None:
                stages.append(
                    {
                        "page": page.page_no,
                        "stage": "raw_layout",
                        "prediction": page.predictions.layout.model_dump(mode="json"),
                    }
                )
            prediction = original_layout(self, conversion, [page])[0]
            if stages is not None:
                stages.append(
                    {
                        "page": page.page_no,
                        "stage": "processed_layout",
                        "prediction": prediction.model_dump(mode="json"),
                    }
                )
            predictions.append(prediction)
        return predictions

    def remove(self, clusters, cluster_type, *args, **kwargs):
        if split_pictures and mode in {"pictures", "both"} and cluster_type == "picture":
            candidates = [
                {
                    "id": c.id,
                    "bbox": c.bbox.model_dump(mode="json"),
                    "confidence": c.confidence,
                }
                for c in clusters
            ]
            tables = [
                {"bbox": c.bbox.model_dump(mode="json")}
                for c in self.special_clusters
                if c.label == "table"
            ]
            decisions = picture_parent_decisions(candidates, tables)
            for decision in decisions:
                audit["pictures"].append({"page": local.page, **decision})
            removed = {decision["parent"]["id"] for decision in decisions}
            clusters = [c for c in clusters if c.id not in removed]
        return original_remove(self, clusters, cluster_type, *args, **kwargs)

    TableStructureModel.predict_tables = tables
    CellMatcher.match_cells = match
    LayoutPostprocessingModel.postprocess_layout = layout
    if split_pictures and mode in {"pictures", "both"}:
        LayoutPostprocessor._remove_overlapping_clusters = remove
    try:
        yield
    finally:
        TableStructureModel.predict_tables = original_tables
        CellMatcher.match_cells = original_match
        LayoutPostprocessingModel.postprocess_layout = original_layout
        LayoutPostprocessor._remove_overlapping_clusters = original_remove


def _attach_table_refs(native: dict, audit: dict) -> None:
    for entry in audit["tables"]:
        candidates = []
        for table in native["tables"]:
            for provenance in table["prov"]:
                if provenance["page_no"] != entry["page"]:
                    continue
                box = provenance["bbox"]
                height = native["pages"][str(entry["page"])]["size"]["height"]
                coords = [box["l"], height - box["t"], box["r"], height - box["b"]]
                if box["coord_origin"] == "TOPLEFT":
                    coords = [box[key] for key in ("l", "t", "r", "b")]
                if max(abs(a - b) for a, b in zip(coords, entry["bbox"])) < 3:
                    candidates.append(table["self_ref"])
        if len(set(candidates)) != 1:
            raise RuntimeError("修复审计无法唯一关联到最终表格")
        entry["table_ref"] = candidates[0]


def complete_repairs(native: dict, audit: dict, *, align_columns: bool) -> None:
    if align_columns:
        audit["tables"].extend(realign_column_cycles(native))
    audit["policy"] = "conservative-v3-picture-rollback"
    _attach_table_refs(native, audit)
    _attach_picture_refs(native, audit)


def _attach_picture_refs(native: dict, audit: dict) -> None:
    for entry in audit["pictures"]:
        references = []
        for child in entry["children"]:
            expected = [child["bbox"][key] for key in ("l", "t", "r", "b")]
            candidates = []
            for picture in native["pictures"]:
                for provenance in picture["prov"]:
                    if provenance["page_no"] != entry["page"]:
                        continue
                    box = provenance["bbox"]
                    height = native["pages"][str(entry["page"])]["size"]["height"]
                    coords = [box["l"], height - box["t"], box["r"], height - box["b"]]
                    if box["coord_origin"] == "TOPLEFT":
                        coords = [box[key] for key in ("l", "t", "r", "b")]
                    if max(abs(a - b) for a, b in zip(coords, expected)) < 3:
                        candidates.append(picture["self_ref"])
            if len(set(candidates)) != 1:
                raise PictureAssociationError(
                    page=entry["page"], child_id=child["id"],
                    candidate_count=len(set(candidates)),
                )
            references.append(candidates[0])
        entry["selected_child_refs"] = references


def convert_with_repairs(
    converter, source: Path, *, mode: str, versions: dict | None = None,
    stages: list | None = None,
) -> tuple[dict, dict]:
    """拆图关联失败后，从原PDF重做一次；回退仍保留表格修复和完整成功检查。"""
    fallback = None
    for split_pictures in (True, False):
        audit = {"version": 1, "tables": [], "pictures": [], "mode": mode}
        if versions is not None:
            audit["versions"] = versions
        attempt_stages = [] if stages is not None else None
        try:
            with _instrument(mode, audit, attempt_stages, split_pictures=split_pictures):
                result = converter.convert(source)
        finally:
            if stages is not None:
                stages.extend(
                    {**record, "conversion_attempt": 1 if split_pictures else 2,
                     "picture_split_enabled": split_pictures and mode in {"pictures", "both"}}
                    for record in attempt_stages
                )
        if result.status.value != "success":
            raise RuntimeError("Docling未完整转换文档")
        native = result.document.model_dump(mode="json", by_alias=True)
        try:
            complete_repairs(native, audit, align_columns=mode in {"table", "both"})
        except PictureAssociationError as exc:
            if not split_pictures:
                raise
            fallback = {
                "reason": "picture_child_reference_unresolved",
                "page": exc.page, "child_id": exc.child_id,
                "candidate_count": exc.candidate_count,
                "attempted_picture_repairs": deepcopy(audit["pictures"]),
            }
            logger.warning(
                "图片拆分关联失败 page=%s child=%s matches=%s；撤回拆图，从原PDF以原生图块重新转换一次",
                exc.page, exc.child_id, exc.candidate_count,
            )
            continue
        if fallback is not None:
            audit["picture_fallback"] = fallback
            audit["picture_strategy"] = "docling_native_fallback"
        else:
            audit["picture_strategy"] = "verified_split" if audit["pictures"] else "docling_native"
        return native, audit
    raise RuntimeError("Docling图片恢复未返回转换结果")
