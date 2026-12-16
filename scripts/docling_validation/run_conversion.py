"""固定版本Docling隔离转换实验入口。"""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import tempfile
import time

from knowledge.ingestion.infrastructure.parsing.docling_converter import (
    _attach_picture_refs as _attach_picture_refs,
    _save,
    convert_with_repairs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-pdf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["baseline", "table", "pictures", "both"],
        default=["baseline", "both"],
    )
    args = parser.parse_args()
    output = args.output_dir or Path(tempfile.mkdtemp(prefix="docling_repairs_"))
    output.mkdir(parents=True, exist_ok=True)
    if any((output / mode).exists() for mode in args.modes):
        raise ValueError("输出目录已包含同名实验，请选择新的目录")
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        artifacts_path=Path("/opt/app-root/src/.cache/docling/models"),
        do_ocr=True,
        do_table_structure=True,
        do_pdf_heading_hierarchy=True,
    )
    options.table_structure_options.mode = TableFormerMode.FAST
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    for mode in args.modes:
        directory = output / mode
        directory.mkdir()
        audit = {}
        stages = []
        started = time.monotonic()
        try:
            native, audit = convert_with_repairs(converter, args.input_pdf, mode=mode, stages=stages)
            _save(
                directory / "payload.json",
                {
                    "status": "success",
                    "document": {"json_content": native},
                    "repair_audit": audit,
                },
            )
            _save(
                directory / "summary.json",
                {
                    "mode": mode,
                    "pages": len(native["pages"]),
                    "seconds": time.monotonic() - started,
                    "input": str(args.input_pdf),
                    "versions": {
                        p: version(p)
                        for p in ("docling-slim", "docling-core", "docling-ibm-models")
                    },
                    "table_repairs": len(audit["tables"]),
                    "picture_decisions": len(audit["pictures"]),
                    "picture_strategy": audit["picture_strategy"],
                },
            )
            print(f"完成 {mode}，结果位于 {directory}", flush=True)
        finally:
            _save(directory / "stages.json", stages)
            _save(directory / "repair_audit.json", audit)


if __name__ == "__main__":
    main()
