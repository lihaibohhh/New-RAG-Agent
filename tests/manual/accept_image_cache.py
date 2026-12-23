"""在显式隔离Redis实例验证真实图片缓存、淘汰与并发预算；不调用模型。"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time

from knowledge.contracts import KnowledgeNotReadyError
from knowledge.foundation.pdf_images import PdfCropRef
from knowledge.rag.infrastructure.image_rendering import ImageRenderService
from knowledge.settings import ImageEvidenceSettings


class MeasuredRenderer(ImageRenderService):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.active = 0
        self.peak = 0

    async def _render(self, reference):
        self.calls += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            return await super()._render(reference)
        finally:
            self.active -= 1


async def batch(service, refs):
    async def one(ref):
        start = time.perf_counter()
        try:
            data = await service.render(ref)
            return {"seconds": time.perf_counter()-start, "ok": True, "bytes": len(data)}
        except KnowledgeNotReadyError:
            return {"seconds": time.perf_counter()-start, "ok": False}

    rows = await asyncio.gather(*(one(ref) for ref in refs))
    durations = sorted(r["seconds"] for r in rows)
    return {"requests": len(rows), "success": sum(r["ok"] for r in rows),
            "busy": sum(not r["ok"] for r in rows),
            "p50_seconds": round(durations[len(durations)//2], 4),
            "p95_seconds": round(durations[max(0, int(len(durations)*.95)-1)], 4)}


async def run(root: Path, manifest_path: Path, url: str) -> None:
    import redis.asyncio as redis

    if "new-react-agent-image-acceptance-20261216:6379" not in url:
        raise ValueError("仅允许本轮明确创建的隔离Redis实例")
    manifest = json.loads(manifest_path.read_bytes())
    refs = [PdfCropRef.from_dict(c["render_ref"]) for c in manifest["cases"]]
    client = redis.from_url(url, decode_responses=False)
    assert await client.ping()
    settings = await client.config_get("maxmemory*")
    settings = {(k.decode() if isinstance(k, bytes) else k):
                (v.decode() if isinstance(v, bytes) else v) for k, v in settings.items()}
    assert settings["maxmemory-policy"] == "allkeys-lfu"
    assert int(settings["maxmemory"]) == 128 * 1024 * 1024
    config = ImageEvidenceSettings(cache_url=url)
    service = MeasuredRenderer(config, source_root=manifest["source_root"])
    result = {}
    try:
        key = service.cache_key(refs[0])
        await client.delete(key)
        before = service.calls
        result["cold_same_20"] = await batch(service, [refs[0]] * 20)
        result["cold_same_20"]["renders"] = service.calls-before
        assert service.calls-before == 1
        before = service.calls
        result["warm_same_20"] = await batch(service, [refs[0]] * 20)
        result["warm_same_20"]["renders"] = service.calls-before
        assert service.calls-before == 0
        different = []
        for i in range(20):
            ref = refs[i % len(refs)]
            box = (ref.bbox[0] + .0002*(i+1), *ref.bbox[1:])
            different.append(replace(ref, bbox=box))
        await client.delete(*(service.cache_key(ref) for ref in different))
        before = service.calls
        result["cold_different_20"] = await batch(service, different)
        result["cold_different_20"].update(renders=service.calls-before, peak_workers=service.peak)
        assert result["cold_different_20"]["success"] == 16
        assert result["cold_different_20"]["busy"] == 4 and service.peak <= 2
        await client.set(key, b"corrupt")
        before = service.calls
        assert (await service.render(refs[0])).startswith(b"\x89PNG")
        result["corrupt_cache_renders"] = service.calls-before
        assert service.calls-before == 1
        expiring = MeasuredRenderer(config.model_copy(update={"cache_ttl": 1}), source_root=manifest["source_root"])
        try:
            await client.delete(key)
            await expiring.render(refs[0])
            await asyncio.sleep(1.2)
            assert not await client.exists(key)
            await expiring.render(refs[0])
            assert expiring.calls == 2
            result["expiry_regenerates"] = True
        finally:
            await expiring.close()
        before = (await client.info("stats"))["evicted_keys"]
        payload = b"x" * (1024*1024)
        for i in range(160):
            await client.set(f"acceptance:pressure:{i}", payload, ex=60)
        after = await client.info("stats")
        memory = await client.info("memory")
        assert after["evicted_keys"] > before
        result["lfu_eviction"] = {"evicted_keys_delta": after["evicted_keys"]-before,
                                  "used_memory": memory["used_memory"],
                                  "used_memory_peak": memory["used_memory_peak"]}
        assert (await service.render(refs[0])).startswith(b"\x89PNG")
        broken = MeasuredRenderer(config.model_copy(update={"cache_url":url.replace(":6379", ":1")}),
                                  source_root=manifest["source_root"])
        try:
            assert (await broken.render(refs[0])).startswith(b"\x89PNG")
            result["connection_failure_fallback"] = True
        finally:
            await broken.close()
        (root / "cache-report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
    finally:
        await service.close()
        await client.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--redis-url", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir() or not root.is_relative_to(Path(tempfile.gettempdir()).resolve()):
        parser.error("--root必须是已创建的系统临时目录")
    asyncio.run(run(root, args.manifest, args.redis_url))


if __name__ == "__main__":
    main()
