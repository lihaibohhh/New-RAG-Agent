"""轻量去噪的误删边界、图表保护、原文保留及重复处理回归。"""

from dataclasses import replace

import pytest

from knowledge.ingestion.document_processing import (
    BlockInfo, DocumentProcessor, FigureBlock, ParsedDocument, RelatedContext,
    RetrievalUnit, SourceRegion, TableBlock, TableCell, TextBlock,
)
from knowledge.ingestion.document_processing.noise import annotate_noise, noise_only, suppression_reason
from knowledge.ingestion.quality import assess_processing_quality


def text(identifier, content, *, page=1, role="body", box=(.1, .2, .8, .25)):
    return TextBlock(BlockInfo(identifier, "doc", (SourceRegion(page, box),), role=role), content)


def document(*blocks, pages=3):
    return ParsedDocument("doc", "研究报告.pdf", "test", tuple(blocks), page_count=pages)


@pytest.mark.parametrize("content", ["分析师", "执业证书编号：S0123456789012", "电话：010-12345678",
                                     "contact@example.test", "S0123456789012", "行业周报", "首席分析师", "报告作者",
                                     "SAC 执业证书编号：S0123456789012 analyst@example.test"])
def test_explicit_metadata_is_retained_without_fact_entry(content):
    original = document(text("noise", content), text("body", "行业需求同比增长12%，新增产能为30万吨。"))
    result = DocumentProcessor(count_tokens=len).process(original)
    assert result.document.blocks[0].text == content
    assert suppression_reason(result.document.blocks[0])
    assert not any("noise" in u.block_ids for u in result.units)
    assert any("body" in u.block_ids for u in result.units)
    assert assess_processing_quality(result).accepted
    assert DocumentProcessor(count_tokens=len).process(result.document) == result


@pytest.mark.parametrize("content", ["13100000000", "20241231", "中国证券行业利润增长12%。",
                                     "分析师预计需求增长20%。", "风险提示", "产品价格下跌风险",
                                     "公司名称", "副标题：供需结构改善",
                                     "公司收入增长20%，业务咨询电话：010-12345678。",
                                     "违约风险增加，必要时可联系邮箱：help@example.test。"])
def test_short_financial_facts_names_and_risk_content_survive(content):
    result = DocumentProcessor(count_tokens=len).process(document(text("keep", content)))
    assert not suppression_reason(result.document.blocks[0])
    assert any(content in u.content for u in result.units)


def test_section_stops_at_business_heading_and_does_not_cross_pages():
    original = document(text("notice", "免责声明", role="heading"),
                        text("legal", "本报告仅供本公司客户使用，不构成投资建议。"),
                        text("risks", "风险提示", role="heading"),
                        text("facts", "原材料价格上涨将压缩利润。"),
                        text("next", "下一页主营业务收入增长20%。", page=2))
    result = DocumentProcessor(count_tokens=len).process(original)
    assert [bool(suppression_reason(b)) for b in result.document.blocks] == [True, True, False, False, False]
    assert {i for u in result.units for i in u.block_ids} == {"risks", "facts", "next"}


def test_short_heading_attaches_to_body_and_preserves_both_original_ids():
    original = document(text("title", "供需分析", role="heading"), text("facts", "全球供给为90万吨。"))
    result = DocumentProcessor(count_tokens=len).process(original)
    assert len(result.units) == 1 and result.units[0].block_ids == ("title", "facts")
    assert "供需分析" in result.units[0].content and "90万吨" in result.units[0].content


def test_contact_neighbor_does_not_remove_distant_company_name():
    original = document(text("label", "分析师", box=(.60, .2, .70, .22)),
                        text("name", "张三", box=(.84, .2, .90, .22)),
                        text("company", "示例集团", box=(.10, .5, .25, .53)))
    result = annotate_noise(original)
    assert suppression_reason(result.blocks[1]) == "contact_neighbor"
    assert not suppression_reason(result.blocks[2])


def test_repeated_margin_requires_distinct_pages_and_retains_interior_text():
    blocks = [text(f"header{p}", "机构研究报告", page=p, box=(.1, .02, .5, .04)) for p in range(1, 4)]
    blocks += [text("body", "机构研究报告", box=(.1, .5, .5, .53))]
    result = annotate_noise(document(*blocks))
    assert all(suppression_reason(b) == "repeated_margin" for b in result.blocks[:3])
    assert not suppression_reason(result.blocks[3])


def test_chart_title_company_context_and_numeric_labels_are_protected():
    title = text("caption", "图1：行业供需情况", role="caption")
    company = text("company", "示例公司盈利预测", role="heading", box=(.1, .05, .9, .08))
    table = TableBlock(BlockInfo("table", "doc", (SourceRegion(1, (.1, .3, .8, .8)),)), 2, 1,
                       (TableCell(0, 1, 0, 1, "产量", column_header=True), TableCell(1, 2, 0, 1, "90")),
                       context=RelatedContext(title_ids=("caption",), text_ids=("company",)))
    inside = text("inside", "010-12345678", box=(.2, .4, .5, .42))
    result = DocumentProcessor(count_tokens=len).process(document(company, title, inside, table))
    assert not any(suppression_reason(b) for b in result.document.blocks)
    assert any(u.block_ids == ("caption",) for u in result.units)
    assert all("示例公司" in u.content for u in result.units if u.purpose == "table_rows")


def test_noise_is_not_reassociated_as_chart_section_or_accepted_by_quality_gate():
    notice = text("notice", "免责声明", role="heading", box=(.1, .04, .9, .06))
    figure = FigureBlock(BlockInfo("figure", "doc", (SourceRegion(1, (.1, .3, .8, .8)),)))
    result = DocumentProcessor(count_tokens=len).process(document(notice, figure))
    assert not result.document.blocks[1].context.text_ids
    injected = RetrievalUnit("bad", "doc", ("notice",), "免责声明", "text", (1,))
    assert not assess_processing_quality(replace(result, units=(injected,))).accepted


def test_noise_only_has_explicit_skip_and_empty_factual_doc_is_not_accepted():
    result = DocumentProcessor(count_tokens=len).process(document(text("noise", "免责声明", role="heading")))
    assert noise_only(result.document) and assess_processing_quality(result).accepted
    empty = replace(result, document=document())
    assert not assess_processing_quality(empty).accepted


def test_quarantined_facts_cannot_be_hidden_as_a_noise_only_skip():
    failed = text("failed", "重要业务事实无法确认")
    failed = replace(failed, info=replace(failed.info, quality_state="excluded"))
    result = DocumentProcessor(count_tokens=len).process(document(text("notice", "免责声明"), failed))
    assert not noise_only(result.document)
    assert not suppression_reason(result.document.blocks[1])
    assert not assess_processing_quality(result).accepted


@pytest.mark.asyncio
async def test_formal_pdf_pipeline_preserves_noise_evidence_and_reports_skip(tmp_path):
    import fitz

    from knowledge.ingestion.contracts import ParseRequest
    from knowledge.ingestion.document_processing import DocumentParseResult, JsonDocumentStore
    from knowledge.ingestion.parsing import DocumentParsingService

    path = tmp_path / "notice.pdf"
    with fitz.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    store = JsonDocumentStore(tmp_path / "evidence", source_root=tmp_path)
    raw = store.save_asset(b'{"parser":"offline fixture"}', media_type="application/json")
    original = replace(document(text("notice", "免责声明", role="heading"), pages=1),
                       source_file="notice.pdf", source_pdf=store.reference_source_pdf(path), raw_parse_asset=raw)

    class Router:
        async def parse_document(self, request, *, store):
            return DocumentParseResult(original, "disabled")

    service = DocumentParsingService(pdf_parser=Router(), other_parser=None, document_store=store,
                                    processor=DocumentProcessor(count_tokens=len))
    result = await service.parse(ParseRequest(str(path)))
    assert result.skip_reason == "noise_only" and not result.chunks
    assert store.load("doc").blocks[0].text == "免责声明"
    audit = store.load_quality_audit("doc")
    assert audit["status"] == "skipped" and audit["skip_reason"] == "noise_only"
