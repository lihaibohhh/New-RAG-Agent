"""将公共表格证据投影为模型可见的检索条目。"""

from knowledge.contracts import TableEvidence


def table_evidence_item(evidence: TableEvidence) -> dict:
    item = evidence.to_dict()
    pages = "、".join(str(p) for p in evidence.source_pages) or "未知"
    scope = (
        f"仅含行区间[{evidence.row_start}, {evidence.row_end})，共{evidence.total_rows}行；"
        "不是全表，不得据此做全表计数或排名。"
        if evidence.truncated else "完整表格。"
    )
    continuation = ""
    if evidence.next_row_start is not None:
        continuation = (
            "\n继续读取可调用query_internal_knowledge，"
            f"table_chunk_id={evidence.anchor_chunk_id!r}，"
            f"table_block_id={evidence.table_block_id!r}，"
            f"row_start={evidence.next_row_start}。"
        )
    item.update(
        chunk_id=evidence.evidence_id, source=evidence.source_file,
        page=evidence.source_pages[0] if evidence.source_pages else None,
        doc_type="table", role="neighbor", supplement_kind="table", position="next",
        content_truncated=evidence.truncated,
        content=(
            f"[来源：{evidence.source_file} 第{pages}页；关联命中 {evidence.anchor_chunk_id}]\n"
            + f"再次读取使用原始anchor_chunk_id={evidence.anchor_chunk_id!r}；当前chunk_id是临时证据ID，不能用于查库。\n"
            + scope + continuation
            + ("\n解析诊断：" + "、".join(evidence.issues) if evidence.issues else "")
            + "\n" + evidence.content
        ),
    )
    return item
