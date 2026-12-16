"""单任务隔离转换进程；超时由父进程终止，模型不进入Web进程。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from .docling_converter import _save, convert_with_repairs, verify_versions


def convert(
    input_pdf: Path,
    output: Path,
    *,
    ocr: bool,
    force_ocr: bool,
    mode: str,
    timeout: int,
) -> None:
    versions = verify_versions()
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from pypdfium2 import PdfDocument

    with PdfDocument(input_pdf) as pdf:
        if not 1 <= len(pdf) <= 50:
            raise ValueError("PDF必须在1至50页之间")
    options = PdfPipelineOptions(
        artifacts_path=Path("/opt/app-root/src/.cache/docling/models"),
        do_ocr=ocr,
        do_table_structure=True,
        do_pdf_heading_hierarchy=True,
        document_timeout=float(timeout),
    )
    options.ocr_options.force_full_page_ocr = force_ocr
    options.table_structure_options.mode = TableFormerMode.FAST
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    started = time.monotonic()
    native, audit = convert_with_repairs(
        converter, input_pdf, mode=mode, versions=versions,
    )
    _save(
        output,
        {
            "status": "success",
            "document": {"json_content": native},
            "repair_audit": audit,
            "conversion_seconds": time.monotonic() - started,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["baseline", "both"], default="both")
    parser.add_argument("--ocr", choices=["true", "false"], default="true")
    parser.add_argument("--force-ocr", choices=["true", "false"], default="false")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    convert(
        args.input,
        args.output,
        ocr=args.ocr == "true",
        force_ocr=args.force_ocr == "true",
        mode=args.mode,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
