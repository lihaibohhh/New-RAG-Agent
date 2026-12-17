"""只读重放真实解析证据，对照人工图块标签；仅报告写入新临时文件。"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import tempfile
import time

from knowledge.ingestion.document_processing import JsonDocumentStore
from knowledge.ingestion.document_processing.figure_policy import POLICY_VERSION, figure_decisions
from knowledge.ingestion.infrastructure.parsing.figure_context import enrich_figure_context


def key(source: str, page: int, bbox) -> tuple:
    return source, page, tuple(round(v, 5) for v in bbox)


def flat(text: str) -> str:
    return "".join(text.split())


async def replay(evidence: Path, labels_path: Path, output: Path, *, source_root: Path | None = None) -> dict:
    labels = json.loads(labels_path.read_text(encoding="utf-8"))["cases"]
    expected = {key(i["source_file"], i["page"], i["bbox"]): i for i in labels}
    if len(expected) != len(labels):
        raise ValueError("人工标签图块不唯一")
    reader = JsonDocumentStore(evidence, source_root=source_root)
    documents, outcomes, seen = [], [], set()
    started = time.monotonic()
    for path in sorted((evidence / "documents").glob("*.json")):
        original = reader.load(json.loads(path.read_text(encoding="utf-8"))["document_id"])
        if original.source_pdf is None:
            continue
        store = JsonDocumentStore(evidence, source_root=source_root or original.source_pdf.root_path, defer_images=True)
        document = await enrich_figure_context(original, store)
        by_id = {b.info.block_id: b for b in document.blocks}
        decisions = figure_decisions(document)
        candidates = sorted((d for d in decisions if d.action == "enhance"), key=lambda d: -d.priority)[:6]
        selected = {d.block_id for d in candidates}
        documents.append({"source_file": document.source_file,
                          "counts": dict(Counter(d.action for d in decisions)),
                          "selected_with_cap6": len(selected)})
        for decision in decisions:
            block = by_id[decision.block_id]
            region = block.info.regions[0]
            lookup = key(document.source_file, region.page, region.bbox)
            label = expected.get(lookup)
            if label is None:
                continue
            seen.add(lookup)
            titles = [by_id[i].text for i in block.context.title_ids]
            outcomes.append({"id": label["id"], "label": label["label"],
                             "action": decision.action, "reason": decision.reason,
                             "selected": decision.block_id in selected, "titles": titles,
                             "title_recovered": not label.get("expected_title") or any(
                                 flat(label["expected_title"]) == flat(t) for t in titles)})
    if seen != set(expected):
        raise ValueError(f"人工标签未完全匹配：{len(seen)}/{len(expected)}")
    noise = [o for o in outcomes if o["label"] == "noise"]
    business = [o for o in outcomes if o["label"] == "business"]
    report = {"policy_version": POLICY_VERSION, "documents": documents,
              "matched_labels": len(outcomes), "noise_labels": len(noise),
              "noise_filtered": sum(o["action"] == "noise" for o in noise),
              "known_noise_selected": [o["id"] for o in noise if o["selected"]],
              "business_preserved": sum(o["action"] not in {"noise", "ineligible"} for o in business),
              "business_titles_recovered": sum(o["title_recovered"] for o in business),
              "elapsed_seconds": round(time.monotonic()-started, 2), "outcomes": outcomes}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    if report["business_preserved"] != len(business) or report["business_titles_recovered"] != len(business):
        raise ValueError("业务图片或图题回归失败；诊断已保存")
    if report["known_noise_selected"]:
        raise ValueError("已确认噪声仍占视觉名额；诊断已保存")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path("tests/fixtures/figure_review_labels.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-root", type=Path, help="原始语料根目录，可覆盖证据中记录的旧部署路径")
    args = parser.parse_args()
    output = args.output or Path(tempfile.mkdtemp(prefix="figure-rules-replay-")) / "report.json"
    report = asyncio.run(replay(args.evidence, args.labels, output, source_root=args.source_root))
    print(json.dumps({"report": str(output), **{k: v for k, v in report.items()
                                              if k not in {"outcomes", "documents"}}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
