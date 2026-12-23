"""在独立临时目录验证指定图块的真实视觉摘要，不更新知识库。"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile

from knowledge.ingestion.document_processing import DocumentProcessor, FigureBlock, JsonDocumentStore
from knowledge.ingestion.infrastructure.parsing.figure_vision import FigureVisionEnricher
from knowledge.ingestion.infrastructure.parsing.figure_context import enrich_figure_context
from knowledge.ingestion.infrastructure.parsing.tokenization import TokenizerTokenCounter
from knowledge.settings import FigureVisionSettings


async def run(args: argparse.Namespace) -> Path:
    source = JsonDocumentStore(args.evidence_root, source_root=args.source_root)
    documents = list((source.root / "documents").glob("*.json"))
    if len(documents) != 1:
        raise ValueError("输入目录应恰好包含一份测试文档")
    document_id = json.loads(documents[0].read_text(encoding="utf-8"))["document_id"]
    document = source.load(document_id)
    figures = [b for b in document.blocks if isinstance(b, FigureBlock) and b.info.native_ref in args.figure_ref]
    if len(figures) != len(set(args.figure_ref)) or any(b.asset is None for b in figures):
        raise ValueError("指定图片不存在、重复或缺少图像资产")
    selected_figures = {b.info.block_id for b in figures}
    def select(document):
        selected = set(selected_figures)
        selected.update(i for b in document.blocks if isinstance(b, FigureBlock) and b.info.block_id in selected_figures
                        for i in (*b.context.title_ids, *b.context.text_ids))
        selected.update(i for b in document.blocks if isinstance(b, FigureBlock) and b.info.block_id in selected_figures
                        and b.context_view for i in b.context_view.boundary_text_ids)
        return replace(document, blocks=tuple(b for b in document.blocks if b.info.block_id in selected))
    original = select(document)
    destination = Path(tempfile.mkdtemp(prefix="figure_vision_validation_"))
    store = JsonDocumentStore(destination, source_root=args.source_root)
    for asset in [document.raw_parse_asset, *(a for b in figures for a in (
        b.asset, b.context_view.asset if b.context_view else None, b.vision.response_asset if b.vision else None,
    ))]:
        if asset is not None:
            saved = store.save_asset(source.load_asset(asset), media_type=asset.media_type,
                                     width_px=asset.width_px, height_px=asset.height_px)
            if saved != asset:
                raise ValueError("测试资产身份变化")
    if args.complete_context:
        document = await enrich_figure_context(document, store, block_ids=selected_figures)
    document = select(document)
    key = os.environ.get(args.key_env, "")
    if not args.skip_vision and not key and args.base_url.startswith("https://api.deepseek.com"):
        raise ValueError("未配置视觉API凭据")
    config = FigureVisionSettings(enabled=not args.skip_vision, base_url=args.base_url, model=args.model, api_key=key,
                                  max_figures_per_document=len(figures), max_tokens=args.max_tokens,
                                  thinking_mode="disabled" if args.disable_thinking else "provider_default")
    counter = TokenizerTokenCounter(args.tokenizer, 448) if args.tokenizer else len
    processor = DocumentProcessor(count_tokens=counter, max_tokens=448)
    baseline = processor.process(original)
    enriched = await FigureVisionEnricher(config).enrich(document, store)
    store.save(enriched)
    processed = processor.process(enriched)
    report = {"scope": "selected_figure_semantics_only", "document_id": document.document_id,
              "model": config.model, "vision_enabled": config.enabled, "context_completion": args.complete_context,
              "warnings": enriched.warnings, "figures": []}
    for figure in (b for b in enriched.blocks if isinstance(b, FigureBlock)):
        def texts(result):
            return [u.content for u in result.units if figure.info.block_id in u.block_ids]
        report["figures"].append({
            "ref": figure.info.native_ref, "source_pages": [r.page for r in figure.info.regions],
            "input_asset_id": figure.asset.asset_id,
            "vision_input_asset_id": figure.vision.input_asset_id if figure.vision else None,
            "context": {"titles": figure.context.title_ids, "texts": figure.context.text_ids},
            "context_view": figure.context_view.asset.storage_key if figure.context_view else None,
            "vision": figure.vision is not None,
            "summary": figure.vision.summary if figure.vision else None,
            "uncertainties": figure.vision.uncertainties if figure.vision else (),
            "before": texts(baseline), "after": texts(processed),
        })
    report["max_chunk_tokens"] = max((counter(u.content) for u in processed.units), default=0)
    report["token_counter"] = args.tokenizer or "characters_test_only"
    report["responses"] = store.load_quality_audit(document.document_id).get("figure_vision_responses", [])
    (destination / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--figure-ref", action="append", required=True)
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--key-env", default="INGESTION_VISION_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--tokenizer")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--complete-context", action="store_true")
    parser.add_argument("--skip-vision", action="store_true")
    print(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
