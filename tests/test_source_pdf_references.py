"""源PDF只引用不复制；验证根目录、指纹与引用往返。"""
from dataclasses import replace

import pytest

from knowledge.ingestion.document_processing import (
    DocumentValidationError, JsonDocumentStore, ParsedDocument,
)


def test_source_reference_round_trip_without_pdf_copy(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    path = corpus / "report.pdf"
    path.write_bytes(b"source PDF fixture")
    store = JsonDocumentStore(tmp_path / "evidence", source_root=corpus)
    reference = store.reference_source_pdf(path)
    assert reference.relative_path == "report.pdf"
    assert reference.size_bytes == path.stat().st_size
    assert not store.root.exists()
    document = ParsedDocument("doc", "report.pdf", "test", source_pdf=reference)
    store.save(document)
    assert store.load("doc") == document
    assert store.resolve_source_pdf(reference) == path
    assert not list(store.root.rglob("*.pdf"))


@pytest.mark.parametrize("change", ["missing", "size", "same_size"])
def test_changed_source_is_rejected(tmp_path, change):
    path = tmp_path / "report.pdf"
    path.write_bytes(b"AAAA")
    store = JsonDocumentStore(tmp_path / "evidence")
    reference = store.reference_source_pdf(path)
    if change == "missing":
        path.unlink()
    else:
        path.write_bytes(b"BBBB" if change == "same_size" else b"longer")
    with pytest.raises(DocumentValidationError):
        store.resolve_source_pdf(reference)


def test_configured_root_can_relocate_corpus_but_not_escape_it(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    source = old / "report.pdf"
    source.write_bytes(b"source")
    store = JsonDocumentStore(tmp_path / "evidence", source_root=old)
    reference = store.reference_source_pdf(source)
    new = tmp_path / "new"
    new.mkdir()
    (new / "report.pdf").write_bytes(source.read_bytes())
    relocated = JsonDocumentStore(store.root, source_root=new)
    assert relocated.resolve_source_pdf(reference) == new / "report.pdf"
    with pytest.raises(DocumentValidationError):
        relocated.reference_source_pdf(source)
    for path in ("../outside.pdf", "/outside.pdf", "C:/outside.pdf", "..\\outside.pdf"):
        with pytest.raises(DocumentValidationError):
            relocated.resolve_source_pdf(replace(reference, relative_path=path))


def test_symlink_outside_corpus_is_rejected(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"outside")
    linked = corpus / "linked.pdf"
    try:
        linked.symlink_to(outside)
    except OSError:
        pytest.skip("当前Windows环境不允许创建符号链接")
    store = JsonDocumentStore(tmp_path / "evidence", source_root=corpus)
    with pytest.raises(DocumentValidationError):
        store.reference_source_pdf(linked)
