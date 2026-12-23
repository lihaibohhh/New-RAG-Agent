"""只读重放已有Docling响应，在系统临时目录对比两种图片存储方式。"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import time

from knowledge.foundation.pdf_images import PdfCropRef
from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import DocumentProcessor, JsonDocumentStore
from knowledge.ingestion.infrastructure.parsing.docling_document import adapt_docling_document
from knowledge.ingestion.infrastructure.parsing.figure_context import enrich_figure_context
from knowledge.rag.infrastructure.image_rendering import ImageRenderService
from knowledge.settings import ImageEvidenceSettings


def tree_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


async def probe(evidence: Path, sources: Path, samples: int) -> dict:
    original = JsonDocumentStore(evidence, source_root=sources)
    records = []
    files = sorted((evidence / "documents").glob("*.json"), key=lambda p: p.stat().st_size, reverse=True)
    with tempfile.TemporaryDirectory(prefix="deferred-images-probe-") as temporary:
        for path in files:
            data = json.loads(path.read_bytes())
            if data.get("parser_name") != "docling" or not data.get("source_pdf"):
                continue
            old = original.load(data["document_id"])
            raw = json.loads(original.load_asset(old.raw_parse_asset))
            segments = raw.get("segments")
            if segments is None:
                segments = [{"segment": 1, "page_offset": 0, "raw_parse_asset": asdict(old.raw_parse_asset)}]
            payloads = [(segment, json.loads((evidence / segment["raw_parse_asset"]["storage_key"]).read_bytes()))
                        for segment in segments]
            request = ParseRequest(str(original.resolve_source_pdf(old.source_pdf)), source_root=str(sources))
            modes = {}
            for deferred in (False, True):
                mode = "deferred" if deferred else "eager"
                store = JsonDocumentStore(Path(temporary) / str(len(records)) / mode,
                                          source_root=sources, defer_images=deferred)
                source = store.reference_source_pdf(request.file_path)
                started = time.perf_counter()
                documents = [adapt_docling_document(
                    request, payload, store=store, source_pdf=source,
                    page_offset=segment["page_offset"], segment_id=f"segment_{segment['segment']:04d}",
                ) for segment, payload in payloads]
                document = replace(documents[0], blocks=tuple(b for doc in documents for b in doc.blocks))
                document = await enrich_figure_context(document, store)
                store.save(document)
                processed = DocumentProcessor(count_tokens=len).process(document)
                pngs = list(store.root.rglob("*.png"))
                modes[mode] = {
                    "bytes": tree_bytes(store.root), "png_count": len(pngs),
                    "png_bytes": sum(p.stat().st_size for p in pngs),
                    "replay_seconds": round(time.perf_counter() - started, 3),
                    "units": [(u.unit_id, u.content) for u in processed.units],
                }
                if deferred:
                    references = [b.context_view.asset if b.context_view else b.asset
                                  for b in document.blocks if b.kind == "figure" and b.asset]
                    if references:
                        service = ImageRenderService(ImageEvidenceSettings(), source_root=sources)
                        try:
                            started = time.perf_counter()
                            image = await service.render(references[0])
                            modes[mode]["cold_render_seconds"] = round(time.perf_counter() - started, 3)
                            modes[mode]["rendered_bytes"] = len(image)
                            assert isinstance(references[0], PdfCropRef)
                        finally:
                            await service.close()
                    assert not pngs
            assert modes["eager"].pop("units") == modes["deferred"].pop("units")
            records.append({"source_file": old.source_file, "retrieval_units_equal": True, **modes})
            if len(records) >= samples:
                break
    eager_bytes = sum(r["eager"]["bytes"] for r in records)
    deferred_bytes = sum(r["deferred"]["bytes"] for r in records)
    return {
        "documents": records, "eager_bytes": eager_bytes, "deferred_bytes": deferred_bytes,
        "reduction_percent": round(100 * (1 - deferred_bytes / eager_bytes), 2) if eager_bytes else None,
        "scope": "已有真实Docling响应重放；包含结构化文档、原生响应和图片，不含质量审计快照、向量及SQLite。"
                 "检索单元使用字符计数器，只对比内容一致性；不调用模型、解析服务或正式数据库。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("data/knowledge/evidence"))
    parser.add_argument("--sources", type=Path, default=Path("FinancialResearchReportData"))
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.samples <= 10:
        parser.error("--samples 必须在1至10之间")
    print(json.dumps(asyncio.run(probe(args.evidence.resolve(), args.sources.resolve(), args.samples)),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
