"""Chroma 目录校验、健康检查与只读管理访问。"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from knowledge.contracts import KnowledgeNotReadyError
from knowledge.foundation.vector_index import COLLECTION_NAME, VECTOR_FORMAT, VECTOR_FORMAT_KEY


def validate_chroma_directory(chroma_dir: str) -> Path:
    """拒绝错误目录和空 Chroma 实例，并返回规范化目录。"""
    path = Path(chroma_dir).expanduser().resolve()
    if not path.is_dir():
        raise RuntimeError(f"Chroma 目录不存在：{path}")
    database_file = path / "chroma.sqlite3"
    if not database_file.is_file():
        raise RuntimeError(f"Chroma 数据库文件不存在：{database_file}")
    if not os.access(path, os.R_OK | os.W_OK | os.X_OK):
        raise PermissionError(f"Chroma 目录不可读写：{path}")
    return path


class ChromaKnowledgeBaseAdapter:
    """将 Chroma 原生集合结构隔离在 RAG 管理适配器内。"""

    def __init__(
        self,
        *,
        chroma_dir: str,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        if not chroma_dir:
            raise ValueError("chroma_dir 不能为空")
        self._chroma_dir = chroma_dir
        self._collection_name = collection_name

    def _resolved_dir(self) -> str:
        return str(Path(self._chroma_dir))

    def _collection(self) -> Any:
        import chromadb
        from chromadb.config import Settings

        chroma_dir = validate_chroma_directory(self._resolved_dir())
        client = chromadb.PersistentClient(
            path=str(chroma_dir), settings=Settings(anonymized_telemetry=False),
        )
        collection = client.get_collection(self._collection_name, embedding_function=None)
        if (collection.metadata or {}).get(VECTOR_FORMAT_KEY) != VECTOR_FORMAT:
            raise KnowledgeNotReadyError("向量索引格式不匹配，请重新建库")
        return collection

    async def inspect(self) -> dict[str, Any]:
        collection = await asyncio.to_thread(self._collection)
        chunk_count = await asyncio.to_thread(collection.count)
        return {
            "status": "knowledge_base_ready",
            "chunk_count": int(chunk_count),
            "chroma_dir": self._resolved_dir(),
            "collection": self._collection_name,
            "embedding_loaded": False,
            "note": "轻量健康检查；未加载嵌入模型或精排器",
        }

__all__ = ["ChromaKnowledgeBaseAdapter", "validate_chroma_directory"]
