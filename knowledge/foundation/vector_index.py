"""建库与向量检索共同遵循的索引格式。"""

COLLECTION_NAME = "langchain"
VECTOR_FORMAT_KEY = "knowledge_vector_format"
VECTOR_FORMAT = "id-embedding-v1"
FILTER_FIELDS = frozenset({
    "source", "source_file", "page", "source_page", "source_pages", "doc_type", "industry",
})
