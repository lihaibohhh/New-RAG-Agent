"""Compare production BM25 with an isolated FTS5 prototype; never writes source data.

Run with the new_agent interpreter. All reports, indexes and self-created pickle
files live under a new system temporary directory. No model/Redis/Chroma calls.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import platform
import random
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

from knowledge.contracts import KnowledgeDocument
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from scripts.bm25_benchmark_baseline import (
    Bm25CandidateRetriever,
    bm25_tokenizer_fingerprint,
    tokenize_bm25,
)


# These questions are evidence-location probes, not exhaustive relevance labels.
# The tuple is: inspected source rowid, independent answer anchors, two queries.
REAL_CASES = (
    (2961, ("613", "222", "DRAM"), "2026年DRAM和NAND资本支出分别是多少", "DRAM NAND Flash 613 222 资本支出"),
    (1174, ("字节", "2600"), "字节2026年资本开支预计多少亿元", "字节 26年 2600亿 海外 资本开支"),
    (1174, ("字节", "10%+"), "阿里和字节GPU租赁毛利率分别多少", "GPU租赁 毛利率 阿里 字节"),
    (2954, ("内存模组基于", "易失性"), "内存模组基于什么芯片为服务器提供易失性存储", "DRAM 内存模组 高带宽 易失性"),
    (5660, ("NVLink", "3.6TB/s"), "Rubin每个GPU的NVLink带宽达到多少", "ＮＶＬｉｎｋ ３．６ＴＢ／ｓ"),
    (5660, ("NBFP4", "50PFLOPS"), "Rubin GPU的NBFP4推理性能是多少", "Rubin NBFP4 50PFLOPS"),
    (5660, ("三星", "20万亿"), "三星2025年第四季度初步营业利润多少", "三星 2025 Q4 营业利润 20万亿韩元"),
    (19473, ("建投能源", "253%"), "建投能源2025年归母净利润预计同比增长多少", "建投能源 2025年 归母净利润 253% 点火价差"),
    (7640, ("昌政大道", "3900"), "北京昌政大道在南昌竞得土地的楼面价是多少", "南昌 昌政大道 楼面价 3900"),
    (7640, ("首创城发", "3.10%"), "23首创城发MTN001未回售部分票面利率调整到多少", "23 首创城发 MTN001 3.10% 未回售"),
    (10310, ("高途", "口语对练"), "高途把AI大模型应用到了哪些课堂和运营场景", "高途 作业批改 口语对练 社群转化 私域运营"),
    (3012, ("存货", "786.7"), "十四家半导体设备公司2025年前三季度存货金额是多少", "半导体设备 存货 786.7 2025Q1-Q3"),
    (3012, ("现金流", "-30.8"), "十四家半导体设备公司2025年前三季度经营性现金流净额是多少", "经营性现金流 -30.8 半导体设备"),
    (4624, ("纳芯微", "2.5亿元"), "纳芯微2025年度预计亏损多少", "纳芯微 2025 预亏 2亿元 2.5亿元"),
    (340, ("天猫", "鲜朗", "TOP1"), "宠物食品销售榜中天猫排名第一的是哪个品牌", "宠物食品 天猫 TOP1 鲜朗"),
    (3, ("美国取消800美元", "灼识"), "灼识跨境报告提到了美国取消什么金额的免税政策", "灼识 跨境 美国 800美元 免税"),
    (3018, ("中芯国际", "70-75"), "中芯国际2025年全年资本开支指引范围是多少", "中芯国际 2025 资本开支 70-75 亿美元"),
    (3018, ("中芯国际", "95.8%"), "中芯国际2025年第三季度产能利用率是多少", "中芯国际 2025Q3 产能利用率 95.8%"),
    (5113, ("覆铜板", "87%"), "电子树脂电子布和铜箔合计占覆铜板成本多少", "覆铜板 电子树脂 电子布 铜箔 87%"),
    (2084, ("近60%", "个人健康"), "BCG调查有多少消费者已用生成式AI处理个人健康事务", "BCG GenAI 消费者 近60% 健康"),
    (6027, ("盛美上海", "4.33"), "盛美上海2025年第三季度归母扣非净利润多少亿元", "盛美上海 2025 第三季度 扣非净利润 4.33"),
    (549, ("以旧换新1830万辆",), "2024至2025年汽车以旧换新累计多少万辆", "汽车 以旧换新 1830万辆 2024 2025"),
    (10374, ("优路教育", "伴学"), "优路教育将人工智能用于哪些教学和伴学环节", "优路教育 教学内容 智能化生产 个性化 伴学服务"),
)


def normalized(text: str) -> str:
    return "".join(text.casefold().split())


def encoded_tokens(text: str) -> list[str]:
    # Preserve Jieba's exact token boundaries, including 3.6TB/s and 520-560.
    # unicode61 would otherwise split punctuation inside protected tokens again.
    return ["x" + token.encode("utf-8").hex() for token in tokenize_bm25(text)]


def fts_query(text: str) -> str:
    return " OR ".join('"' + token + '"' for token in dict.fromkeys(encoded_tokens(text)))


class Fts5Probe:
    """Contentless index joined to the existing chunks table; experiment only."""

    def __init__(self, path: Path, *, topk_first: bool = False) -> None:
        self.connection = sqlite3.connect(path, timeout=5)
        self.topk_first = topk_first

    def build(self) -> None:
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        # Rebuild only this probe's isolated copy, which may already have the
        # production writer's index. Never point Fts5Probe at a live database.
        self.connection.execute("DROP TABLE IF EXISTS chunk_terms")
        self.connection.execute("CREATE VIRTUAL TABLE chunk_terms USING fts5(terms, content='')")
        cursor = self.connection.execute("SELECT rowid,content FROM chunks ORDER BY rowid")
        with self.connection:
            while rows := cursor.fetchmany(500):
                self.connection.executemany(
                    "INSERT INTO chunk_terms(rowid,terms) VALUES(?,?)",
                    ((rowid, " ".join(encoded_tokens(text))) for rowid, text in rows),
                )

    def retrieve(self, query: str, *, top_k: int = 5) -> list[KnowledgeDocument]:
        expression = fts_query(query)
        if not expression:
            return []
        if self.topk_first:
            sql = (
                "SELECT c.chunk_id,c.content,c.metadata_json,c.document_id "
                "FROM (SELECT rowid,bm25(chunk_terms) AS score FROM chunk_terms "
                "WHERE chunk_terms MATCH ? ORDER BY bm25(chunk_terms),rowid LIMIT ?) hits "
                "JOIN chunks c ON c.rowid=hits.rowid ORDER BY hits.score,hits.rowid"
            )
        else:
            sql = (
                "SELECT c.chunk_id,c.content,c.metadata_json,c.document_id "
                "FROM chunk_terms JOIN chunks c ON c.rowid=chunk_terms.rowid "
                "WHERE chunk_terms MATCH ? ORDER BY bm25(chunk_terms),c.rowid LIMIT ?"
            )
        rows = self.connection.execute(sql, (expression, top_k)).fetchall()
        return [KnowledgeDocument(
            content=content, metadata=json.loads(metadata), document_id=document_id or chunk_id,
        ) for chunk_id, content, metadata, document_id in rows]

    def replace(self, chunk_id: str, content: str) -> None:
        with self.connection:
            rowid, old = self.connection.execute(
                "SELECT rowid,content FROM chunks WHERE chunk_id=?", (chunk_id,),
            ).fetchone()
            self.connection.execute(
                "INSERT INTO chunk_terms(chunk_terms,rowid,terms) VALUES('delete',?,?)",
                (rowid, " ".join(encoded_tokens(old))),
            )
            self.connection.execute("UPDATE chunks SET content=? WHERE rowid=?", (content, rowid))
            self.connection.execute(
                "INSERT INTO chunk_terms(rowid,terms) VALUES(?,?)",
                (rowid, " ".join(encoded_tokens(content))),
            )

    def close(self) -> None:
        self.connection.close()


def memory_mib() -> dict[str, float]:
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage", "PrivateUsage",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"rss": counters.WorkingSetSize / 1048576,
                "private": counters.PrivateUsage / 1048576,
                "peak_rss": counters.PeakWorkingSetSize / 1048576}
    import resource
    divisor = 1048576 if sys.platform == "darwin" else 1024
    return {"peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def readonly_backup(source: Path, target: Path) -> dict[str, Any]:
    started = time.perf_counter()
    origin = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    copy = sqlite3.connect(target)
    try:
        origin.execute("PRAGMA query_only=ON")
        origin.backup(copy, pages=512, sleep=0.01)
        count = copy.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        origin.close()
        copy.close()
    return {"chunks": count, "backup_s": time.perf_counter() - started}


def make_questions(path: Path) -> list[dict[str, Any]]:
    connection = sqlite3.connect(path)
    rows = [(r, i, normalized(t)) for r, i, t in connection.execute(
        "SELECT rowid,chunk_id,content FROM chunks ORDER BY rowid")]
    connection.close()
    by_row = {r: text for r, _, text in rows}
    questions = []
    for index, (rowid, anchors, *queries) in enumerate(REAL_CASES):
        needles = [normalized(anchor) for anchor in anchors]
        if not all(needle in by_row.get(rowid, "") for needle in needles):
            raise RuntimeError(f"Source row {rowid} no longer matches inspected evidence")
        gold = [identifier for _, identifier, text in rows if all(n in text for n in needles)]
        for variant, query in enumerate(queries):
            questions.append({"id": f"real-{index:02d}-{variant}", "query": query,
                              "kind": "natural" if variant == 0 else "keywords",
                              "gold": gold, "anchors": anchors, "inspected_rowid": rowid})
    for index, query in enumerate(("zzzxnonexistentprobe7319", "qvmbnonexistent8821")):
        questions.append({"id": f"absent-{index}", "query": query,
                          "kind": "absent_token", "gold": []})
    for index, query in enumerate((
        "台积电2035年全年资本开支精确金额", "高途2037年第四季度营业收入是多少",
        "中芯国际2049年第三季度产能利用率", "纳芯微2040年扣非净利润是多少",
    )):
        questions.append({"id": f"unanswerable-{index}", "query": query,
                          "kind": "missing_fact_stress", "gold": []})
    return questions


def evaluate(questions: list[dict], retriever: Any) -> tuple[dict, list[float]]:
    results, timings = [], []
    for question in questions:
        started = time.perf_counter()
        documents = retriever.retrieve(question["query"])
        timings.append((time.perf_counter() - started) * 1000)
        identifiers = [d.metadata.chunk_id or d.document_id for d in documents]
        relevant = set(question["gold"])
        rank = next((n for n, identifier in enumerate(identifiers, 1) if identifier in relevant), None)
        results.append({**question, "retrieved": identifiers, "rank": rank,
                        "hit1": rank == 1, "hit5": rank is not None,
                        "reciprocal_rank": 1 / rank if rank else 0,
                        "known_evidence_recall5": len(relevant.intersection(identifiers)) / len(relevant)
                        if relevant else None})
    summaries = {}
    for kind in ("all_answerable", "natural", "keywords"):
        selected = [r for r in results if r["gold"] and (
            kind == "all_answerable" or r["kind"] == kind)]
        if selected:
            summaries[kind] = {"questions": len(selected), **{
                key: statistics.mean(r[key] for r in selected)
                for key in ("hit1", "hit5", "reciprocal_rank", "known_evidence_recall5")}}
    for kind in ("absent_token", "missing_fact_stress"):
        selected = [r for r in results if r["kind"] == kind]
        if selected:
            summaries[kind] = {"questions": len(selected),
                               "empty_results": sum(not r["retrieved"] for r in selected)}
    return {"summary": summaries, "details": results}, timings


def synthetic_corpus(path: Path, count: int) -> list[dict]:
    topics = (
        "半导体 晶圆代工 先进封装 资本开支 产能利用率",
        "房地产 楼面价 公积金 新房成交 土地出让",
        "电力 煤价 点火价差 发电量 火电机组",
        "教育 职业培训 招生人数 个性化学习 AI伴学",
        "消费 宠物食品 电商销售 以旧换新 黄金珠宝",
        "新能源 光伏 储能 电池装机 新能源汽车",
        "银行 净息差 净资产收益率 不良贷款 信贷投放",
        "医药 创新药 医疗服务 健康管理 临床试验",
    )
    store = SQLiteChunkStoreAdapter(database_path=str(path))
    randomizer = random.Random(20261208)
    questions = []
    for offset in range(0, count, 500):
        documents = []
        for index in range(offset, min(count, offset + 500)):
            topic = topics[index % len(topics)]
            code = f"probecompany{index:07d}"
            content = (f"证券标识 {code}。{topic}。2026H1营业收入{100 + index % 999}.3亿元，"
                       f"归母净利润同比增长{index % 73}.5%。" +
                       "报告分析行业供需变化、企业经营指标及季度业绩，提示市场竞争与政策风险。" *
                       randomizer.randint(2, 7))
            documents.append(KnowledgeDocument(content=content, document_id=f"s-{index:07d}",
                metadata={"chunk_id": f"s-{index:07d}", "source_file": f"synthetic/{index//30}.pdf",
                          "page": index % 30 + 1, "document_id": f"s-doc-{index//30}"}))
        store.write(documents, batch_label="isolated-probe", global_offset=offset)
    store.finish_ingestion(success=True)
    for index in range(24):
        target = (index * 2851 + 11) % count
        questions.append({"id": f"synthetic-{index}", "kind": "synthetic",
                          "query": f"probecompany{target:07d} {topics[target % 8]} 营业收入",
                          "gold": [f"s-{target:07d}"]})
    return questions


def worker(root: Path, case: str, backend: str, phase: str) -> dict:
    # Import and initialize tokenizers equally before timed backend work.
    from langchain_community.retrievers import BM25Retriever
    del BM25Retriever
    started = time.perf_counter()
    tokenize_bm25("资本开支 HBM4 3.6TB/s")
    tokenizer_s = time.perf_counter() - started
    questions = json.loads((root / case / "questions.json").read_text(encoding="utf-8"))
    is_fts = backend in {"fts5", "fts5_topk"}
    path = root / case / ("fts.sqlite3" if is_fts else "corpus.sqlite3")
    gc.collect()
    before = memory_mib()
    started = time.perf_counter()
    read_s = None
    if is_fts:
        retriever = Fts5Probe(path, topk_first=backend == "fts5_topk")
        if phase == "build":
            retriever.build()
    elif phase == "build":
        store = SQLiteChunkStoreAdapter(database_path=str(path))
        documents = store.list_documents()
        read_s = time.perf_counter() - started
        retriever = Bm25CandidateRetriever.build(documents, top_k=5)
        del documents
    else:
        # Only unpickle our own freshly generated isolated fixture, never user files.
        with (root / case / "bm25.pickle").open("rb") as stream:
            retriever = Bm25CandidateRetriever(pickle.load(stream), top_k=5)
    ready_s = time.perf_counter() - started
    gc.collect()
    after_ready = memory_mib()
    first_started = time.perf_counter()
    first_hits = retriever.retrieve(questions[0]["query"])
    first_ms = (time.perf_counter() - first_started) * 1000
    assert first_hits, "Expected a known fixture hit"
    if phase in {"build", "compare"}:
        quality, timings = evaluate(questions, retriever)
        # A second pass samples sustained queries, separate from first-query latency.
        _, repeated_timings = evaluate(questions, retriever)
        timings += repeated_timings
    else:
        quality, timings = {}, []
    after_queries = memory_mib()
    cache_save_s = None
    if backend == "bm25" and phase == "build":
        started = time.perf_counter()
        with (root / case / "bm25.pickle").open("wb") as stream:
            pickle.dump(retriever.backend, stream, protocol=pickle.HIGHEST_PROTOCOL)
        cache_save_s = time.perf_counter() - started
    if is_fts:
        retriever.close()
    result = {"case": case, "backend": backend, "phase": phase,
              "tokenizer_warmup_s": tokenizer_s, "ready_s": ready_s,
              "corpus_read_s": read_s, "first_query_ms": first_ms,
              "query_count": len(timings),
              "query_p50_ms": statistics.median(timings) if timings else None,
              "query_p95_ms": sorted(timings)[math.ceil(len(timings)*.95)-1] if timings else None,
              "memory_before_mib": before, "memory_ready_mib": after_ready,
              "memory_after_queries_mib": after_queries,
              "private_growth_mib": after_ready.get("private", 0) - before.get("private", 0),
              "cache_save_s": cache_save_s, "quality": quality}
    write_json(root / case / f"{backend}_{phase}.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "quality"}), flush=True)
    return result


def self_check(root: Path) -> dict:
    path = root / "correctness.sqlite3"
    store = SQLiteChunkStoreAdapter(database_path=str(path))
    documents = [KnowledgeDocument(content=text, document_id=f"check-{i}", metadata={
        "chunk_id": f"check-{i}", "source_file": "fixture.pdf", "page": i + 1,
        "block_ids_json": '["block-1"]', "next_chunk_id": "check-2",
    }) for i, text in enumerate((
        "台积电资本开支520-560亿美元，HBM4带宽3.6TB/s。",
        "银行存款利率下降。", "新能源汽车销量增长。"))]
    store.write(documents, batch_label="checks", global_offset=0)
    store.finish_ingestion(success=True)
    fts = Fts5Probe(path)
    fts.build()
    assert encoded_tokens("HBM4 3.6TB/s") == encoded_tokens("ＨＢＭ４ ３．６ＴＢ／ｓ")
    result = fts.retrieve("3.6TB/s")
    assert result[0].content == documents[0].content
    assert result[0].metadata.to_dict() == documents[0].metadata.to_dict()
    assert fts.retrieve("zzzznonexistent7431") == []
    assert fts.retrieve('" OR * : ( )') == []
    assert fts.connection.execute("SELECT terms FROM chunk_terms LIMIT 1").fetchone()[0] is None
    for query in ("资本开支", "3.6TB/s", "HBM4", "银行 新能源", "zzznomatch"):
        original = fts.retrieve(query)
        fts.topk_first = True
        optimized = fts.retrieve(query)
        assert [(d.document_id, d.content, d.metadata.to_dict()) for d in original] == [
            (d.document_id, d.content, d.metadata.to_dict()) for d in optimized]
        fts.topk_first = False
    fts.replace("check-0", "台积电先进封装资本开支。")
    assert not fts.retrieve("3.6TB/s")
    assert fts.retrieve("先进封装")[0].document_id == "check-0"
    try:
        with fts.connection:
            rowid, text = fts.connection.execute(
                "SELECT rowid,content FROM chunks WHERE chunk_id='check-0'").fetchone()
            fts.connection.execute(
                "INSERT INTO chunk_terms(chunk_terms,rowid,terms) VALUES('delete',?,?)",
                (rowid, " ".join(encoded_tokens(text))))
            fts.connection.execute("DELETE FROM chunks WHERE rowid=?", (rowid,))
            raise RuntimeError("intentional rollback")
    except RuntimeError:
        pass
    assert fts.retrieve("先进封装")[0].document_id == "check-0"
    with fts.connection:
        fts.connection.execute(
            "INSERT INTO chunk_terms(chunk_terms,rowid,terms) VALUES('delete',?,?)",
            (rowid, " ".join(encoded_tokens(text))))
        fts.connection.execute("DELETE FROM chunks WHERE rowid=?", (rowid,))
    assert fts.retrieve("先进封装") == []
    fts.close()
    reopened = Fts5Probe(path)
    assert reopened.retrieve("存款利率")[0].document_id == "check-1"
    reopened.close()
    # Deliberately common terms: FTS5 IDF floor vs rank_bm25 positive-score filter.
    common = [KnowledgeDocument(content="资本开支", document_id=f"common-{i}",
                               metadata={"chunk_id": f"common-{i}"}) for i in range(3)]
    baseline_empty = not Bm25CandidateRetriever.build(common, top_k=5).retrieve("资本开支")
    common_path = root / "common.sqlite3"
    common_store = SQLiteChunkStoreAdapter(database_path=str(common_path))
    common_store.write(common, batch_label="common", global_offset=0)
    common_store.finish_ingestion(success=True)
    common_fts = Fts5Probe(common_path)
    common_fts.build()
    fts_nonempty = bool(common_fts.retrieve("资本开支"))
    common_fts.close()
    assert baseline_empty and fts_nonempty
    return {"status": "passed", "checks": ["protected_token_and_width", "body_metadata_identity",
            "empty_and_query_syntax", "no_duplicate_fts_body", "replace_removes_old_terms",
            "transaction_rollback", "atomic_delete", "reopen", "common_term_scoring_difference",
            "topk_before_hydration_equivalence"],
            "common_term_difference": {"current_bm25_empty": baseline_empty,
                                       "fts5_returns_matches": fts_nonempty}}


def run_child(root: Path, case: str, backend: str, phase: str) -> dict:
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                    str(root), case, backend, phase], check=True,
                   env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
    return json.loads((root / case / f"{backend}_{phase}.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing Chunk SQLite, opened read-only")
    parser.add_argument("--synthetic-count", type=int, default=68128)
    parser.add_argument("--worker", nargs=4, metavar=("ROOT", "CASE", "BACKEND", "PHASE"))
    args = parser.parse_args()
    if args.worker:
        root, case, backend, phase = args.worker
        worker(Path(root), case, backend, phase)
        return
    if not args.source or not args.source.is_file():
        parser.error("--source must identify an existing Chunk SQLite database")
    if not 0 <= args.synthetic_count <= 100000:
        parser.error("--synthetic-count must be between 0 and 100000")
    root = Path(tempfile.mkdtemp(prefix="fts5_bm25_probe_"))
    print(f"ISOLATED_REPORT_ROOT={root}", flush=True)
    checks = self_check(root)
    print("CORRECTNESS=" + json.dumps(checks), flush=True)
    real = root / "real"
    real.mkdir()
    source_info = readonly_backup(args.source, real / "corpus.sqlite3")
    SQLiteChunkStoreAdapter(database_path=str(real / "corpus.sqlite3")).require_ready()
    write_json(real / "questions.json", make_questions(real / "corpus.sqlite3"))
    cases = ["real"]
    if args.synthetic_count:
        synthetic = root / "synthetic"
        synthetic.mkdir()
        write_json(synthetic / "questions.json",
                   synthetic_corpus(synthetic / "corpus.sqlite3", args.synthetic_count))
        cases.append("synthetic")
    report = {"environment": {"python": sys.version, "platform": platform.platform(),
              "sqlite": sqlite3.sqlite_version, "tokenizer": bm25_tokenizer_fingerprint()},
              "source": source_info, "checks": checks, "results": [], "limitations": [
                  "Known-answer anchor probes; relevance judgments are incomplete, not a held-out benchmark.",
                  "No embeddings/reranker/LLM evaluated; only lexical retrieval.",
                  "Fresh processes; OS file caches not cleared; tokenizer imports warmed equally.",
                  "Memory = process private/RSS; excludes OS file cache and Redis server memory.",
                  "BM25 restore uses a self-created local pickle, excludes Redis network and HMAC costs.",
                  "FTS5 uses OR, encoded existing Jieba tokens, default BM25 k1=1.2 b=.75.",
                  "Synthetic scalability data is not the desktop production corpus.",
              ]}
    for case in cases:
        readonly_backup(root / case / "corpus.sqlite3", root / case / "fts.sqlite3")
        for backend in ("bm25", "fts5"):
            print(f"START {case} {backend} build", flush=True)
            report["results"].append(run_child(root, case, backend, "build"))
            print(f"START {case} {backend} restore", flush=True)
            report["results"].append(run_child(root, case, backend, "restore"))
        print(f"START {case} fts5_topk compare", flush=True)
        report["results"].append(run_child(root, case, "fts5_topk", "compare"))
        folder = root / case
        report.setdefault("sizes_bytes", {})[case] = {
            "body_database": (folder / "corpus.sqlite3").stat().st_size,
            "body_and_fts_database": (folder / "fts.sqlite3").stat().st_size,
            "bm25_pickle": (folder / "bm25.pickle").stat().st_size,
        }
        write_json(root / "report.json", report)
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["script_sha256"] = digest
    write_json(root / "report.json", report)
    print(f"REPORT={root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
