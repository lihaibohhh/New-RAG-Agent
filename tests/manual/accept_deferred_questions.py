"""对真实新建临时库复验缺失信息标记，使用已冻结的四类问题。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import tempfile


async def run(root: Path, plan_path: Path, replay: bool = False) -> None:
    import httpx

    from agent_tools.config import FigureReaderConfig
    from agent_tools.evidence import FigureQuestionReader
    from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
    from knowledge.rag.infrastructure.page_evidence import PageEvidenceReader
    from knowledge.settings import ImageEvidenceSettings

    for name in list(os.environ):
        if name.startswith("FIGURE_READER_"):
            os.environ.pop(name)
    key = "offline-replay" if replay else (
        os.environ.get("INGESTION_VISION_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", ""))
    if not key:
        raise ValueError("缺少已授权模型凭据")
    fresh = root / "fresh-fixed"
    report = json.loads((fresh / "report.json").read_bytes())
    plan = json.loads(plan_path.read_bytes())
    questions = {c["id"]: c["question"] for c in plan["cases"]}
    calls = []
    recorded = json.loads((root / "question-calls.json").read_bytes()) if replay else None

    class Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if len(calls) >= 8:
                raise RuntimeError("acceptance_api_budget_exhausted")
            if recorded is not None:
                item = recorded[len(calls)]
                calls.append(item)
                return httpx.Response(item["status"], json=item["response"], request=request)
            async with httpx.AsyncHTTPTransport(retries=0) as inner:
                response = await inner.handle_async_request(request)
                await response.aread()
            item = {"status": response.status_code}
            if response.is_success:
                item["response"] = response.json()
            calls.append(item)
            (root / "question-calls.json").write_text(json.dumps(calls, ensure_ascii=False, indent=2), encoding="utf-8")
            return response

    chunks = SQLiteChunkStoreAdapter(database_path=str(fresh / "chunks.sqlite3"))
    rows = await chunks.list_chunks()
    pages = PageEvidenceReader(corpus=chunks, root=fresh / "evidence", source_root=root / "inputs",
                               image_config=ImageEvidenceSettings(
                                   cache_url="redis://new-react-agent-image-acceptance-20261216:6379/0"))
    reader = FigureQuestionReader(FigureReaderConfig(
        enabled=True, base_url="https://api.deepseek.com", model="deepseek-flash", api_key=key,
        max_tokens=1600, thinking_mode="disabled",
    ), transport=Transport())
    results = []
    try:
        for name in ["gdp", "penetration", "index", "photo"]:
            target = next(i for i in report["selected_figures"] if i["case"] == name)
            anchor = next(c.chunk_id for c in rows if target["block_id"] in json.loads(c.metadata.get("block_ids_json", "[]")))
            evidence = await pages.figure(anchor, target["block_id"])
            for repeat in range(2):
                try:
                    answer, usage = await reader.read(evidence, questions[name])
                    result = {"case": name, "repeat": repeat + 1, "replayed": replay, **answer, "usage": usage}
                except (ValueError, KeyError, httpx.HTTPError) as exc:
                    result = {"case": name, "repeat": repeat + 1, "error": type(exc).__name__}
                results.append(result)
                filename = "question-replay-report.json" if replay else "question-report.json"
                (root / filename).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        await pages.close()


def main() -> None:
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--replay", action="store_true", help="只重放已有响应，不调用外部API")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir() or not root.is_relative_to(Path(tempfile.gettempdir()).resolve()):
        parser.error("--root必须是已创建的系统临时目录")
    asyncio.run(run(root, args.plan, args.replay))


if __name__ == "__main__":
    main()
