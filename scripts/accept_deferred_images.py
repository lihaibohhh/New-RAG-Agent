"""真实视觉API验收；复用解析证据，产物仅写入显式指定的系统临时目录。"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unicodedata


CASES = [
    ("gdp", "跨境电商ERP", "全球GDP(2020-2025年)", "核对本图图题、柱与线分别表示什么、左右轴的单位。不要转录数值。"),
    ("regions", "跨境电商ERP", "全球各区域GDP增速", "本图比较哪些区域的什么指标，纵轴单位是什么？不要转录数值。"),
    ("penetration", "跨境电商ERP", "核心市场与新兴市场电商渗透率", "图中横轴、纵轴和圆形大小分别表示什么？只说明可见定义和单位。"),
    ("retail", "互联网行业2026", "国内社会消费品零售总额及增速", "目标图的柱形和折线分别表示什么，分别对应哪一侧坐标轴，单位是什么？不要转录数值。"),
    ("index", "互联网行业2026", "指数月度涨跌幅", "目标图比较的两个指数叫什么？是月度涨跌幅还是指数点位，单位是什么？不要转录数值。"),
    ("dimensions", "医疗智能体", "四维模型", "医疗智能体重构医院核心竞争力的四个维度有哪些？只列目标图明确可见的维度名称。"),
    ("workflow", "医疗智能体", "规模化落地闭环路径", "本图闭环路径包含哪些明确标注的主要环节？不要把相邻图或正文的建议补入路径。"),
    ("photo", "医疗智能体", "团队及专家委员会合影", "这张图是否是统计图？能否从中确认左右坐标轴及其单位？缺少时明确说明无法确认。"),
]


def flat(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def copy_json_tree(source, destination, asset, seen: set[str]) -> None:
    if asset is None or asset.storage_key in seen:
        return
    seen.add(asset.storage_key)
    raw = source.load_asset(asset)
    saved = destination.save_asset(raw, media_type="application/json")
    if saved != asset:
        raise ValueError("原生响应身份变化")
    payload = json.loads(raw)
    for segment in payload.get("segments", []):
        from knowledge.ingestion.document_processing import AssetRef

        copy_json_tree(source, destination, AssetRef(**segment["raw_parse_asset"]), seen)


async def prepare(root: Path, evidence: Path, sources: Path) -> None:
    from knowledge.foundation.pdf_images import render_pdf_crop
    from knowledge.ingestion.document_processing import FigureBlock, JsonDocumentStore, TableBlock
    from knowledge.ingestion.infrastructure.parsing.figure_context import enrich_figure_context

    source = JsonDocumentStore(evidence, source_root=sources)
    store = JsonDocumentStore(root / "evidence", source_root=sources, defer_images=True)
    docs = [source.load(json.loads(p.read_bytes())["document_id"])
            for p in (evidence / "documents").glob("*.json")]
    prepared = {}
    selected = []
    for identifier, phrase, title, question in CASES:
        matches = []
        for doc in docs:
            if phrase not in doc.source_file:
                continue
            by_id = {b.info.block_id: b for b in doc.blocks}
            for block in doc.blocks:
                if not isinstance(block, FigureBlock) or block.info.quality_state == "excluded":
                    continue
                names = " / ".join(getattr(by_id.get(i), "text", "") for i in block.context.title_ids)
                if flat(title) in flat(names):
                    matches.append((doc, block, names))
        if len(matches) != 1:
            raise ValueError(f"验收样本{identifier}来源不唯一，数量={len(matches)}")
        old, block, name = matches[0]
        if old.document_id not in prepared:
            path = await asyncio.to_thread(source.resolve_source_pdf, old.source_pdf)
            reference = await asyncio.to_thread(store.reference_source_pdf, path)
            if reference.sha256 != old.source_pdf.sha256:
                raise ValueError("源PDF指纹变化")
            await asyncio.to_thread(copy_json_tree, source, store, old.raw_parse_asset, set())
            blocks = []
            for item in old.blocks:
                if isinstance(item, (FigureBlock, TableBlock)):
                    region = next((r for r in item.info.regions if r.bbox is not None), None)
                    crop = store.reference_crop(str(path), region.page, region.bbox) if region else None
                    item = replace(item, asset=crop)
                    if isinstance(item, FigureBlock):
                        view = item.context_view
                        if view is not None:
                            view = replace(view, asset=store.reference_crop(
                                str(path), view.region.page, view.region.bbox,
                            ))
                        item = replace(item, vision=None, context_view=view)
                blocks.append(item)
            doc = replace(old, source_pdf=reference, blocks=tuple(blocks))
            doc = await enrich_figure_context(doc, store)
            await asyncio.to_thread(store.save, doc)
            prepared[doc.document_id] = doc
        doc = prepared[old.document_id]
        figure = next(b for b in doc.blocks if b.info.block_id == block.info.block_id)
        image_ref = figure.context_view.asset if figure.context_view else figure.asset
        raw = await asyncio.to_thread(render_pdf_crop, image_ref, source_root=sources)
        preview = root / "previews" / f"{identifier}.png"
        preview.parent.mkdir(exist_ok=True)
        preview.write_bytes(raw)
        selected.append({"id": identifier, "document_id": doc.document_id,
                         "block_id": block.info.block_id, "title": name,
                         "source_file": doc.source_file, "pages": [r.page for r in block.info.regions],
                         "question": question, "image_sha256": hashlib.sha256(raw).hexdigest(),
                         "render_ref": asdict(image_ref)})
    if list(store.root.rglob("*.png")):
        raise AssertionError("证据目录意外保存PNG")
    save(root / "manifest.json", {"cases": selected, "source_root": str(sources),
                                   "phase": "prepared_before_model_calls"})
    print(json.dumps({"root": str(root), "cases": len(selected), "documents": len(prepared)}, ensure_ascii=False), flush=True)


async def run(root: Path, label: str, max_calls: int) -> None:
    import httpx

    from agent_tools.config import FigureReaderConfig
    from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
    from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
    from knowledge.ingestion.document_processing import JsonDocumentStore
    from knowledge.ingestion.infrastructure.parsing.figure_vision import FigureVisionEnricher
    from knowledge.ingestion.infrastructure.parsing.tokenization import TokenizerTokenCounter
    from knowledge.ingestion.parsing import parse_result_to_documents
    from knowledge.ingestion.quality import assess_document_quality
    from knowledge.ingestion.parsing import DocumentParsingService
    from knowledge.ingestion.contracts import ParseRequest
    from knowledge.ingestion.document_processing import DocumentProcessor, DocumentParseResult
    from knowledge.rag.infrastructure.page_evidence import PageEvidenceReader
    from knowledge.settings import FigureVisionSettings

    output = root / label
    output.mkdir(exist_ok=False)
    manifest = json.loads((root / "manifest.json").read_bytes())
    sources = Path(manifest["source_root"])
    source = JsonDocumentStore(root / "evidence", source_root=sources, defer_images=True)
    destination = JsonDocumentStore(output / "evidence", source_root=sources, defer_images=True)
    key = os.environ.get("INGESTION_VISION_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise ValueError("验收所需模型凭据未配置")
    base_url = "https://api.deepseek.com"
    model = "deepseek-flash"
    count = 0
    calls = []

    class CountedTransport(httpx.AsyncBaseTransport):
        def __init__(self):
            self.inner = httpx.AsyncHTTPTransport(retries=0)

        async def handle_async_request(self, request):
            nonlocal count
            if count >= max_calls:
                raise RuntimeError("acceptance_api_budget_exhausted")
            count += 1
            number = count
            response = await self.inner.handle_async_request(request)
            await response.aread()
            record = {"call": number, "status": response.status_code}
            if response.is_success:
                record["response"] = response.json()
            calls.append(record)
            save(output / "calls" / f"{number:03d}.json", record)
            return response

        async def aclose(self):
            # 多个正式适配器分别关闭各自Client，共享传输在验收结束统一关闭。
            pass

    transport = CountedTransport()
    config = FigureVisionSettings(enabled=True, base_url=base_url, model=model, api_key=key,
                                  max_figures_per_document=8, max_tokens=1600, thinking_mode="disabled")
    enricher = FigureVisionEnricher(config, transport=transport)
    counter = TokenizerTokenCounter("BAAI/bge-small-zh-v1.5", 448)
    processor = DocumentProcessor(count_tokens=counter, max_tokens=448)
    groups = {}
    for case in manifest["cases"]:
        groups.setdefault(case["document_id"], []).append(case)
    chunks = SQLiteChunkStoreAdapter(database_path=str(output / "chunks.sqlite3"))
    results = []
    for document_id, cases in groups.items():
        doc = source.load(document_id)
        selected = {c["block_id"] for c in cases}
        # 保留全文上下文及质检范围，只为预先选定图块执行真实视觉调用。
        async def selected_enrich(document, store):
            hidden = {b.info.block_id: b for b in document.blocks
                      if b.kind == "figure" and b.info.block_id not in selected}
            masked = replace(document, blocks=tuple(
                replace(b, info=replace(b.info, role="furniture")) if b.info.block_id in hidden else b
                for b in document.blocks))
            enriched = await enricher.enrich(masked, store)
            return replace(enriched, blocks=tuple(hidden.get(b.info.block_id, b) for b in enriched.blocks))

        class ReplayRouter:
            async def parse_document(self, request, *, store):
                return DocumentParseResult(doc, "auto")

        copy_json_tree(source, destination, doc.raw_parse_asset, set())
        baseline = await asyncio.to_thread(assess_document_quality, doc, destination)
        if not baseline.accepted:
            raise ValueError("重放文档未通过真实源PDF质量检查")
        parser = DocumentParsingService(pdf_parser=ReplayRouter(), other_parser=None,
                                        document_store=destination, processor=processor,
                                        figure_enricher=selected_enrich)
        started = time.perf_counter()
        parsed = await parser.parse(ParseRequest(
            str(destination.resolve_source_pdf(doc.source_pdf)), source_root=str(sources)))
        saved = destination.load(doc.document_id)
        assert saved == destination.load(doc.document_id)
        documents = parse_result_to_documents(parsed, original_path=str(destination.resolve_source_pdf(doc.source_pdf)))
        chunks.write(documents, batch_label="real-vision-acceptance", global_offset=0)
        before_repeat = count
        # 只检查已成功生成解释的复用；失败图保留失败，不在该检查中隐式重试。
        selected = {b.info.block_id for b in saved.blocks if b.kind == "figure"
                    and b.info.block_id in selected and b.vision is not None}
        repeated = await selected_enrich(saved, destination)
        assert repeated == saved and count == before_repeat
        for case in cases:
            block = next(b for b in saved.blocks if b.info.block_id == case["block_id"])
            anchors = [d for d in documents if case["block_id"] in json.loads(d.metadata.get("block_ids_json", "[]"))]
            summaries = [d for d in anchors if d.content.startswith("【视觉模型生成")]
            results.append({**case, "vision": asdict(block.vision) if block.vision else None,
                            "anchor_chunk_id": anchors[0].metadata.chunk_id if anchors else None,
                            "summary_chunks": [d.content for d in summaries],
                            "document_quality": saved.blocks[0].info.quality_state,
                            "repeat_enrichment_api_calls": count - before_repeat,
                            "document_elapsed_seconds": round(time.perf_counter() - started, 3)})
        save(output / "summary.json", {"results": results, "calls": count})
        print(json.dumps({"stage": "enhanced", "document": doc.source_file, "calls": count}, ensure_ascii=False), flush=True)
    chunks.finish_ingestion(success=True)
    # 适配器环境覆盖只作用于本次验收进程，不修改正式容器设置。
    for name in list(os.environ):
        if name.startswith("FIGURE_READER_"):
            os.environ.pop(name)
    reader = FigureQuestionReader(FigureReaderConfig(enabled=True, base_url=base_url, model=model,
                                                    api_key=key, max_tokens=1600, thinking_mode="disabled"),
                                  transport=transport)
    pages = PageEvidenceReader(corpus=chunks, root=destination.root, source_root=sources)

    class Service:
        list_page_evidence = pages.list
        read_figure_evidence = pages.figure

    tool = create_evidence_tool(retrieval_service=Service(), vision_reader=reader)
    try:
        for case in results:
            case["answers"] = []
            for repeat in range(2):
                started = time.perf_counter()
                result = await tool.ainvoke({"anchor_chunk_id": case["anchor_chunk_id"], "action": "figure",
                                            "block_id": case["block_id"], "query": case["question"]})
                assert "base64" not in json.dumps(result) and key not in json.dumps(result)
                case["answers"].append({"repeat": repeat + 1, "result": result,
                                         "seconds": round(time.perf_counter() - started, 3)})
                save(output / "report.json", {"results": results, "calls": count,
                                               "token_counter": counter.model_name,
                                               "pngs_in_evidence": len(list(destination.root.rglob("*.png")))})
            print(json.dumps({"stage": "answered", "case": case["id"], "calls": count}, ensure_ascii=False), flush=True)
    finally:
        await pages.close()
        await transport.inner.aclose()
    usage = [c["response"].get("usage", {}) for c in calls if c.get("response")]
    save(output / "usage.json", {"calls": count, "usage": usage})
    print(json.dumps({"stage": "finished", "calls": count, "output": str(output)}, ensure_ascii=False), flush=True)


def main() -> None:
    for name in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2"):
        os.environ[name] = "false"
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=["prepare", "run"], required=True)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--max-calls", type=int, default=32)
    parser.add_argument("--evidence", type=Path, default=Path("/app/data/knowledge/evidence"))
    parser.add_argument("--sources", type=Path, default=Path("/app/FinancialResearchReportData"))
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(Path(tempfile.gettempdir()).resolve()) or not root.is_dir():
        parser.error("--root 必须是预先创建的系统临时目录")
    if Path(args.label).name != args.label or args.label in {".", ".."}:
        parser.error("--label 必须是单个目录名")
    if args.phase == "prepare":
        asyncio.run(prepare(root, args.evidence.resolve(), args.sources.resolve()))
    else:
        asyncio.run(run(root, args.label, args.max_calls))


if __name__ == "__main__":
    main()
