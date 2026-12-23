"""固定八份研报的隔离扩样：冻结输入后，经建库 Docling 转换入口解析。"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import time

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    DocumentParseResult,
    DocumentProcessor,
    JsonDocumentStore,
)
from knowledge.ingestion.infrastructure.parsing.docling_pdf import DoclingServiceAdapter
from knowledge.ingestion.infrastructure.parsing.figure_context import (
    enrich_figure_context,
)
from knowledge.ingestion.infrastructure.parsing.tokenization import (
    TokenizerTokenCounter,
)
from knowledge.ingestion.parsing import DocumentParsingService


SELECTION = [
    ("vera", "电子行业周报：AI&半导体：英伟达发布Vera Rubin平台", [1, 5, 6]),
    ("magnesium", "镁行业深度（Ⅲ）", [1, 5, 6, 9, 12, 14]),
    ("packaging", "半导体行业先进封装与测试专题报告", [1, 6, 8, 9, 11, 20]),
    ("property", "房地产行业2026年投资策略：地产筑底分化", [1, 6, 9, 11, 16, 39, 45]),
    ("power", "美国电力研究系列二", [1, 5, 6, 7, 8, 9, 12, 19, 37]),
    ("logistics", "2025中国跨境电商物流行业研究", [1, 2, 3, 4]),
    ("duolingo", "教育行业事件点评：多邻国25Q2", [2]),
    ("medical", "医疗服务及消费医疗中报总结", [5, 6, 7, 8, 14]),
]


def save(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def prepare(corpus: Path) -> Path:
    import fitz

    root = Path(tempfile.mkdtemp(prefix="pdf_stability_"))
    inputs = root / "inputs"
    inputs.mkdir()
    files = list(corpus.rglob("*.pdf"))
    samples = []
    for identifier, phrase, pages in SELECTION:
        candidates = [p for p in files if phrase in p.stem]
        if len(candidates) != 1:
            raise ValueError(f"样本{identifier}来源不唯一")
        source, output = candidates[0], inputs / f"{identifier}.pdf"
        with fitz.open(source) as original, fitz.open() as selected:
            for page in pages:
                selected.insert_pdf(original, from_page=page - 1, to_page=page - 1)
            selected.save(output)
        samples.append(
            {
                "id": identifier,
                "source_file": source.relative_to(corpus).as_posix(),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "pages": pages,
                "input_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            }
        )
    # 一页扫描压力样本，仅验证本地OCR，不参与外部图片调用。
    medical = next(p for p in files if "医疗服务及消费医疗中报总结" in p.stem)
    with fitz.open(medical) as original, fitz.open() as scanned:
        original_page = original[5]
        pixels = original_page.get_pixmap(matrix=fitz.Matrix(1.7, 1.7), alpha=False)
        page = scanned.new_page(
            width=original_page.rect.width, height=original_page.rect.height
        )
        page.insert_image(page.rect, stream=pixels.tobytes("png"))
        scanned.save(inputs / "medical_scan.pdf")
    samples.append(
        {
            "id": "medical_scan",
            "source_file": medical.relative_to(corpus).as_posix(),
            "pages": [6],
            "synthetic_scan": True,
            "input_sha256": hashlib.sha256(
                (inputs / "medical_scan.pdf").read_bytes()
            ).hexdigest(),
        }
    )
    save(
        root / "manifest.json",
        {"version": 1, "samples": samples, "created_before_conversion": True},
    )
    return root


async def parse(
    root: Path,
    url: str,
    tokenizer: str,
    *,
    replay: bool = False,
    label: str | None = None,
    samples: list[str] | None = None,
) -> None:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    adapter = DoclingServiceAdapter(
        base_url=url,
        poll_interval=1,
        task_timeout=1800,
        max_pages_per_task=50,
        segment_retries=0,
    )
    if not replay:
        await adapter.ensure_ready()
    output_root = root / "runs" / label if label else root
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for sample in manifest["samples"]:
        if samples and sample["id"] not in samples:
            continue
        identifier = sample["id"]
        directory = output_root / identifier
        if directory.exists():
            raise ValueError(f"{identifier}已有输出，不覆盖")
        directory.mkdir()
        store = JsonDocumentStore(directory / "evidence", source_root=root / "inputs")
        path = root / "inputs" / f"{identifier}.pdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != sample["input_sha256"]:
            raise ValueError("冻结输入已变化")
        started = time.monotonic()
        try:
            if replay:
                from knowledge.ingestion.infrastructure.parsing.docling_converter import (
                    complete_repairs,
                )
                from knowledge.ingestion.infrastructure.parsing.docling_document import (
                    adapt_docling_document,
                )

                original_store = JsonDocumentStore(root / identifier / "evidence")
                original_data = json.loads(
                    next((original_store.root / "documents").glob("*.json")).read_text(
                        encoding="utf-8"
                    )
                )
                original = original_store.load(original_data["document_id"])
                wrapper = json.loads(
                    original_store.load_asset(original.raw_parse_asset)
                )
                segments = wrapper["segments"]
                if len(segments) != 1:
                    raise ValueError("固定短页包应只有一个原生段")
                from knowledge.ingestion.document_processing import AssetRef

                payload = json.loads(
                    original_store.load_asset(
                        AssetRef(**segments[0]["raw_parse_asset"])
                    )
                )
                complete_repairs(
                    payload["document"]["json_content"],
                    payload["repair_audit"],
                    align_columns=True,
                )
                document = adapt_docling_document(
                    ParseRequest(str(path)),
                    payload,
                    store=store,
                    segment_id="segment_0001",
                )
            else:
                document = await adapter.parse_document(
                    ParseRequest(str(path)), store=store
                )
            counter = TokenizerTokenCounter(tokenizer, 448)
            processor = DocumentProcessor(count_tokens=counter)
            baseline = processor.process(document)
            save(
                directory / "baseline.json",
                {
                    "document": document.to_dict(),
                    "units": [asdict(u) for u in baseline.units],
                },
            )

            class Recorded:
                async def parse_document(self, request, *, store):
                    return DocumentParseResult(
                        document, "auto", warnings=document.warnings
                    )

            service = DocumentParsingService(
                pdf_parser=Recorded(),
                other_parser=None,
                document_store=store,
                processor=processor,
                context_enricher=enrich_figure_context,
            )
            result = await service.parse(ParseRequest(str(path)))
            saved = store.load(document.document_id)
            save(directory / "chunks.json", [asdict(chunk) for chunk in result.chunks])
            tables = [b for b in saved.blocks if b.kind == "table"]
            figures = [b for b in saved.blocks if b.kind == "figure"]
            summary = {
                "id": identifier,
                "status": "parsed",
                "document_id": saved.document_id,
                "tables": len(tables),
                "figures": len(figures),
                "chunks": len(result.chunks),
                "max_tokens": max(
                    (counter(c.content) for c in result.chunks), default=0
                ),
                "context_figures": sum(bool(b.context_links) for b in figures),
                "warnings": result.warnings,
                "seconds": time.monotonic() - started,
            }
        except Exception as exc:
            summary = {
                "id": identifier,
                "status": "failed",
                "error_type": type(exc).__name__,
                "seconds": time.monotonic() - started,
            }
            save(directory / "failure.json", {**summary, "error": str(exc)})
        summaries.append(summary)
        save(output_root / "parse_summary.json", summaries)
        print(
            json.dumps(
                {k: v for k, v in summary.items() if k != "warnings"},
                ensure_ascii=False,
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "parse", "replay"])
    parser.add_argument(
        "--corpus", type=Path, default=Path("FinancialResearchReportData")
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:5001")
    parser.add_argument("--tokenizer")
    parser.add_argument("--label")
    parser.add_argument("--samples", nargs="+")
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(args.corpus.resolve()))
    else:
        if args.root is None or not args.tokenizer:
            parser.error("parse需要--root和本地--tokenizer")
        if args.action == "replay" and not args.label:
            parser.error("replay需要--label，避免覆盖基线")
        asyncio.run(
            parse(
                args.root.resolve(),
                args.url,
                args.tokenizer,
                replay=args.action == "replay",
                label=args.label,
                samples=args.samples,
            )
        )


if __name__ == "__main__":
    main()
