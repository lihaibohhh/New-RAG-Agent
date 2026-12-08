"""评测数据集生成所需的 Chunk 数据源。"""

import asyncio
import os
from pathlib import Path

from langchain_core.documents import Document


def load_all_chunks(chunk_store_path: Path) -> list[Document]:
    """通过 RAG 管理服务读取全量 Chunk，不加载 Embedding 模型。"""
    if os.getenv("KNOWLEDGE_SERVICE_URL", "").strip():
        from knowledge.client import create_configured_rag_service

        async def read_remote_chunks():
            rag_service = create_configured_rag_service()
            try:
                return await rag_service.read_chunks()
            finally:
                await rag_service.close()

        stored_chunks = asyncio.run(read_remote_chunks())
        source_label = os.environ["KNOWLEDGE_SERVICE_URL"]
    else:
        from knowledge.rag.runtime import read_chunks_sync

        stored_chunks = read_chunks_sync(
            chunk_store_path=str(chunk_store_path),
        )
        source_label = str(chunk_store_path)

    print(f"[generator] 通过 RAG 管理服务读取 chunks：{source_label}")
    documents = [
        Document(
            page_content=chunk.content,
            metadata={**dict(chunk.metadata), "chunk_id": chunk.chunk_id},
        )
        for chunk in stored_chunks
    ]
    print(f"[generator] 共读取 {len(documents)} 个 chunks")
    return documents
