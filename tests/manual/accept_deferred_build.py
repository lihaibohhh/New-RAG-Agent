"""隔离验收真实PDF转换、视觉增强、真实向量与SQLite入库，不连接正式索引。"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unicodedata


def flat(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).replace(",", "").split())


async def run(root: Path, label: str) -> None:
    import httpx

    from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
    from knowledge.foundation.embedding import EmbeddingProviderAdapter
    from knowledge.foundation.vector_index import COLLECTION_NAME
    from knowledge.ingestion.document_processing import FigureBlock, JsonDocumentStore
    from knowledge.ingestion.infrastructure.parsing.figure_vision import FigureVisionEnricher
    from knowledge.ingestion.runtime import LocalIngestionService
    from knowledge.rag.infrastructure.page_evidence import PageEvidenceReader
    from knowledge.settings import KnowledgeSettings

    config = KnowledgeSettings.from_env()
    output = root / label
    output.mkdir(exist_ok=False)
    key = os.environ.get("INGESTION_VISION_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise ValueError("缺少已授权真实模型的凭据")
    calls = []

    class Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if len(calls) >= 12:
                raise RuntimeError("acceptance_api_budget_exhausted")
            # _parse_one每份文件使用独立事件循环，验收传输不能跨循环复用连接池。
            async with httpx.AsyncHTTPTransport(retries=0) as inner:
                response = await inner.handle_async_request(request)
                await response.aread()
            record = {"status": response.status_code}
            if response.is_success:
                record["response"] = response.json()
            calls.append(record)
            (output / "calls.json").write_text(json.dumps(calls, ensure_ascii=False, indent=2), encoding="utf-8")
            return response

        async def aclose(self):
            pass

    transport = Transport()
    vision = config.ingestion.figure_vision.model_copy(update={
        "enabled": True, "api_key": key, "thinking_mode": "disabled",
        "max_figures_per_document": 8, "max_tokens": 1600,
    })
    ingestion = config.ingestion.model_copy(update={
        "image_storage": "deferred", "evidence_store_path": str(output / "evidence"),
        "hash_record_path": str(output / "hashes.json"), "figure_vision": vision,
        "batch": config.ingestion.batch.model_copy(update={"workers": 1, "batch_size": 128}),
        "docling": config.ingestion.docling.model_copy(update={
            "enabled": True, "strict_mode": True, "parser_mode": "docling",
            "max_pages_per_task": 3, "task_timeout": 900.0,
        }),
    })
    embeddings = EmbeddingProviderAdapter(model_name=config.shared.embedding_model, device="cpu")
    chunks = SQLiteChunkStoreAdapter(database_path=str(output / "chunks.sqlite3"))

    class IndexChanged:
        count = 0

        async def notify_index_changed(self):
            self.count += 1

    changed = IndexChanged()
    service = LocalIngestionService(
        ingestion, chroma_dir=str(output / "chroma"), embedding_provider=embeddings.get,
        chunk_store_provider=lambda: chunks, knowledge_write_lock=threading.RLock(),
        index_changed_provider=lambda: changed, source_root=str(root / "inputs"),
    )
    adapter = FigureVisionEnricher(vision, transport=transport)
    # 只向已确认的DeepSeek目的地提交前轮同一批图题；其他页面内容只在本机解析。
    plan = json.loads((root / "figure-plan.json").read_bytes())["cases"]
    selection = []

    async def selected_enrich(document, store):
        by_id = {b.info.block_id: b for b in document.blocks}
        selected = set()
        for block in document.blocks:
            if not isinstance(block, FigureBlock):
                continue
            title = " / ".join(getattr(by_id.get(i), "text", "") for i in block.context.title_ids)
            for case in plan:
                if flat(case["title"]).replace("图:", "") in flat(title).replace("图:", ""):
                    selected.add(block.info.block_id)
                    selection.append({"case": case["id"], "block_id": block.info.block_id,
                                      "document_id": document.document_id, "title": title})
        hidden = {b.info.block_id: b for b in document.blocks
                  if isinstance(b, FigureBlock) and b.info.block_id not in selected}
        masked = replace(document, blocks=tuple(
            replace(b, info=replace(b.info, role="furniture")) if b.info.block_id in hidden else b
            for b in document.blocks))
        enhanced = await adapter.enrich(masked, store)
        return replace(enhanced, blocks=tuple(hidden.get(b.info.block_id, b) for b in enhanced.blocks))

    service._document_parser._figure_enricher = selected_enrich
    started = time.perf_counter()
    try:
        report = await service.ingest(str(root / "inputs"))
        repeat = await service.ingest(str(root / "inputs"))
        import chromadb

        collection = chromadb.PersistentClient(path=str(output / "chroma")).get_collection(COLLECTION_NAME)
        count = collection.count()
        store = JsonDocumentStore(output / "evidence", source_root=root / "inputs", defer_images=True)
        documents = [store.load(json.loads(p.read_bytes())["document_id"])
                     for p in (store.root / "documents").glob("*.json")]
        gold = json.loads((root / "gold.json").read_bytes())
        values = []
        for document in documents:
            for expected in gold["table_rows"].get(document.source_file, []):
                candidates = []
                for block in document.blocks:
                    if block.kind != "table":
                        continue
                    for cell in block.cells:
                        if flat(expected["label"]) not in flat(cell.text):
                            continue
                        row = [flat(c.text) for c in block.cells if c.row_start <= cell.row_start < c.row_end]
                        candidates.append(row)
                passed = any(all(flat(v) in row for v in expected["values"]) for row in candidates)
                values.append({"source": document.source_file, **expected, "passed": passed, "rows": candidates})
        # 验证向量回填正文与页内按需读图，均只连接临时索引。
        query = await asyncio.to_thread(embeddings.get().embed_query, "社会消费品零售总额及同比增速")
        nearest = collection.query(query_embeddings=[query], n_results=3)
        ids = nearest["ids"][0]
        hydrated = await chunks.get_chunks_by_ids(ids)
        assert len(hydrated) == len(ids)
        from knowledge.ingestion.infrastructure.parsing.tokenization import TokenizerTokenCounter

        counter = TokenizerTokenCounter(config.ingestion.docling.chunking_tokenizer, 448)
        all_chunks = await chunks.list_chunks()
        maximum = max((counter(c.content) for c in all_chunks), default=0)
        pages = PageEvidenceReader(corpus=chunks, root=store.root, source_root=root / "inputs")
        images = []
        try:
            for item in selection:
                candidates = [c for c in all_chunks if item["block_id"] in json.loads(c.metadata.get("block_ids_json", "[]"))]
                if not candidates:
                    images.append({**item, "readable": False})
                    continue
                image = await pages.figure(candidates[0].chunk_id, item["block_id"])
                images.append({**item, "readable": image is not None, "sha256": image.sha256 if image else None})
        finally:
            await pages.close()
        result = {"ingestion": asdict(report), "repeat": asdict(repeat), "seconds": round(time.perf_counter()-started, 3),
                  "vector_count": count, "chunk_count": len(all_chunks), "max_tokens": maximum,
                  "table_rows": values, "selected_figures": images,
                  "vision_count": sum(b.vision is not None for d in documents for b in d.blocks if b.kind == "figure"),
                  "model_calls": len(calls), "pngs_in_evidence": len(list(store.root.rglob("*.png"))),
                  "vector_hydration": len(hydrated), "index_changed_events": changed.count}
        (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        await service.close()
        await embeddings.close()
        await transport.aclose()


def main() -> None:
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    for name in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2"):
        os.environ[name] = "false"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", default="fresh")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir() or not root.is_relative_to(Path(tempfile.gettempdir()).resolve()):
        parser.error("--root必须是已创建的系统临时目录")
    if Path(args.label).name != args.label or args.label in {".", ".."}:
        parser.error("--label必须是单个目录名")
    asyncio.run(run(root, args.label))


if __name__ == "__main__":
    main()
