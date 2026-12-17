"""建库写入与RAG证据读取共用的文档文件布局和原子I/O。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


# 持久化图块的检索抑制标记，建库写入、在线页目录共同遵守。
FIGURE_NOISE_PREFIX = "figure_noise:"


def document_path(root: Path, document_id: str) -> Path:
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("文档ID不能为空")
    digest = hashlib.sha256(document_id.encode()).hexdigest()
    return root / "documents" / f"{digest}.json"


def read_document(root: Path, document_id: str) -> dict:
    path = document_path(root, document_id)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("文档路径超出证据目录")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("document_id") != document_id:
        raise ValueError("文档身份不匹配")
    return data


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".document-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
