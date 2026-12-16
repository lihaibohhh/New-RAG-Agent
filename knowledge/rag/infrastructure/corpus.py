"""读取正式Chunk语料；请求路径不创建数据库或执行迁移。"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from typing import Any

from knowledge.contracts import KnowledgeDocument, StoredChunk, normalize_chunk_ids
from knowledge.foundation.lexical import tokenize_lexical_text
from knowledge.rag.contracts import ChunkStorePort


class ChunkCorpusAdapter:
    """直接读取已完成的SQLite语料，不持有建库写锁。"""

    def __init__(self, *, store: ChunkStorePort) -> None:
        self._store = store

    def prepare(self) -> None:
        self._store.require_ready()

    def readiness(self) -> dict:
        return self._store.readiness()

    def list_documents(self) -> list[KnowledgeDocument]:
        return self._store.list_documents()

    async def get_chunks_by_ids(self, chunk_ids: list[str] | tuple[str, ...]) -> list[StoredChunk]:
        identifiers = normalize_chunk_ids(chunk_ids)
        if not identifiers:
            return []
        return await self._store.get_chunks_by_ids(identifiers)

    async def list_chunks(
        self, *, source_file: str | None = None, offset: int = 0,
        limit: int | None = None,
    ) -> list[StoredChunk]:
        return await self._store.list_chunks(source_file=source_file, offset=offset, limit=limit)


def _reference_ids(value: Any) -> list[str]:
    if not isinstance(value, str) or len(value) > 8192:
        return []
    try:
        identifiers = json.loads(value)
    except ValueError:
        return []
    if (not isinstance(identifiers, list) or not 0 < len(identifiers) <= 32
            or any(not isinstance(i, str) or not i or len(i) > 1024 for i in identifiers)):
        return []
    return list(dict.fromkeys(identifiers))


class TitleEvidenceResolver:
    """沿双向标题引用读取同文档同页证据；继承标题位置和分数并保留关联依据。"""

    def __init__(self, *, store: ChunkStorePort) -> None:
        self._store = store

    async def resolve(
        self, query: str, documents: list[KnowledgeDocument], *, top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[KnowledgeDocument]:
        return await asyncio.to_thread(self._resolve, query, documents, top_k, filters)

    def _resolve(
        self, query: str, documents: list[KnowledgeDocument], top_k: int,
        filters: dict[str, Any] | None,
    ) -> list[KnowledgeDocument]:
        links, identifiers = {}, []
        for document in documents[:20]:
            meta = document.metadata
            if meta.doc_type != "text" or type(meta.get("linked_evidence_version")) is not int or meta.get("linked_evidence_version") != 1:
                continue
            ids = _reference_ids(meta.get("linked_evidence_chunk_ids_json"))
            if len(set(identifiers) | set(ids)) > 64:
                continue
            links[meta.chunk_id] = ids
            identifiers.extend(ids)
        fetched = self._store.get_documents_by_ids(list(dict.fromkeys(identifiers))) if identifiers else []
        by_id = {d.metadata.chunk_id: d for d in fetched}
        query_tokens = None
        output, seen_ids, seen_images, seen_blocks = [], set(), set(), set()
        for anchor in documents[:20]:
            meta = anchor.metadata
            owner = meta.get("linked_evidence_block_id")
            anchor_ids = set(_reference_ids(meta.get("block_ids_json")))
            anchor_pages = set(meta.source_pages or ((meta.source_page,) if meta.source_page else ()))
            candidates = []
            if isinstance(owner, str) and owner and anchor_ids and 0 < len(anchor_pages) <= 5:
                for identifier in links.get(meta.chunk_id, []):
                    candidate = by_id.get(identifier)
                    if candidate is None:
                        continue
                    cm = candidate.metadata
                    pages = set(cm.source_pages or ((cm.source_page,) if cm.source_page else ()))
                    if (cm.doc_type not in {"table", "image"}
                            or not meta.get("document_id") or cm.get("document_id") != meta.get("document_id")
                            or cm.source_file != meta.source_file or not pages or not pages <= anchor_pages
                            or _reference_ids(cm.get("block_ids_json")) != [owner]
                            or not anchor_ids <= set(_reference_ids(cm.get("context_title_ids_json")))
                            or cm.get("quality_state", "usable") not in {"usable", "uncertain"}
                            or filters and not cm.matches(filters)):
                        continue
                    candidates.append(candidate)
            document = anchor
            if candidates:
                if owner in seen_blocks:
                    continue
                if query_tokens is None:
                    query_tokens = {t for t in tokenize_lexical_text(query) if len(t) > 1}

                def score(candidate: KnowledgeDocument) -> tuple[int, bool]:
                    content = candidate.content
                    # 行组选择关注数据行，避免反复出现的标题和表头淹没行标签。
                    body = content[content.index("[行"):] if "[行" in content else content
                    tokens = set(tokenize_lexical_text(body))
                    return (sum(min(len(t), 8) for t in query_tokens & tokens),
                            not candidate.metadata.get("vision_generated", False))

                chosen = max(candidates, key=score)
                document = replace(chosen, metadata=replace(
                    chosen.metadata, retrieval_score=meta.retrieval_score,
                    extra={**chosen.metadata.extra, "evidence_anchor_chunk_id": meta.chunk_id,
                           "evidence_resolution": "title_link"},
                ))
            dm = document.metadata
            block_ids = _reference_ids(dm.get("block_ids_json"))
            image_key = (dm.get("document_id"), tuple(block_ids)) if dm.doc_type == "image" and block_ids else None
            if dm.chunk_id in seen_ids or image_key is not None and image_key in seen_images:
                continue
            seen_ids.add(dm.chunk_id)
            seen_blocks.update(block_ids)
            if image_key is not None:
                seen_images.add(image_key)
            output.append(document)
            if len(output) >= top_k:
                break
        return output
