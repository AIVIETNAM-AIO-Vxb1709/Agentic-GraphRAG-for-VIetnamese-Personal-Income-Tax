"""
Mô-đun schema: Định nghĩa Neo4j Graph Schema, Node Properties, Relationship Types, Constraints và Indexes.

Hỗ trợ lưu trữ All-in-one:
- Nodes & Properties (:Document, :Chunk)
- Edge Relationships (:BELONGS_TO, :REFERENCES, :GUIDED_BY, :IMPLEMENTED_BY, :AMENDED_BY, :REPLACED_BY)
- Unique Constraints (doc_id, chunk_id)
- Range Indexes (doc_id, effective_date, expiration_date, official_number)
- Dense Vector Index (1024 chiều, Cosine similarity - cho BGE-M3)
- Fulltext Search Index (BM25 keyword search - cho Chunk text & Document title)
"""

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class GraphSchema:
    """Định nghĩa cấu trúc dữ liệu, ràng buộc (Constraints) và chỉ mục (Indexes) cho Neo4j Graph DB."""

    # 1. Khai báo thuộc tính cho Node :Document
    DOCUMENT_PROPERTIES: Dict[str, str] = {
        "doc_id": "Mã định danh duy nhất của văn bản (VD: L_38_2019_QH14)",
        "official_number": "Số hiệu chính thức của văn bản (VD: 38/2019/QH14)",
        "title": "Tiêu đề/tên gọi đầy đủ của văn bản pháp luật",
        "doc_type": "Loại văn bản (Luật, Nghị định, Thông tư, Nghị quyết)",
        "effective_date": "Ngày bắt đầu có hiệu lực (định dạng YYYY-MM-DD)",
        "expiration_date": "Ngày hết hiệu lực thi hành (YYYY-MM-DD hoặc null)",
    }

    # 2. Khai báo thuộc tính cho Node :Chunk
    CHUNK_PROPERTIES: Dict[str, str] = {
        "chunk_id": "Mã định danh duy nhất của chunk (VD: L_38_2019_QH14_A1)",
        "doc_id": "Mã định danh văn bản chứa chunk này",
        "official_number": "Số hiệu chính thức của văn bản",
        "text": "Nội dung văn bản chi tiết thuộc chunk",
        "effective_date": "Ngày hiệu lực áp dụng cho chunk (YYYY-MM-DD)",
        "expiration_date": "Ngày hết hiệu lực của chunk (YYYY-MM-DD hoặc null)",
        "levels": "Thông tin phân cấp cấu trúc (Chương, Điều, Khoản, Điểm)",
        "dense_vector": "Mảng Dense Vector nhúng 1024 chiều (BGE-M3 model)",
    }

    # 3. Khai báo danh mục loại Cạnh (Relationship Types)
    RELATIONSHIPS: Dict[str, str] = {
        "BELONGS_TO": "(:Chunk)-[:BELONGS_TO]->(:Document) - Chunk thuộc về Văn bản",
        "REFERENCES": "(:Chunk)-[:REFERENCES {evidence: str}]->(:Chunk) - Dẫn chiếu/trích dẫn pháp lý",
        "GUIDED_BY": "(:Document)-[:GUIDED_BY]->(:Document) - Văn bản hướng dẫn thi hành",
        "IMPLEMENTED_BY": "(:Document)-[:IMPLEMENTED_BY]->(:Document) - Văn bản quy định chi tiết",
        "AMENDED_BY": "(:Document)-[:AMENDED_BY]->(:Document) - Văn bản sửa đổi, bổ sung",
        "REPLACED_BY": "(:Document)-[:REPLACED_BY]->(:Document) - Văn bản bị thay thế bởi văn bản mới",
    }

    # 4. Ràng buộc duy nhất (Unique Constraints)
    CONSTRAINTS: List[str] = [
        "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE;",
        "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE;",
    ]

    # 5. Chỉ mục thuộc tính cơ bản (Range Indexes)
    RANGE_INDEXES: List[str] = [
        "CREATE INDEX chunk_doc_id_idx IF NOT EXISTS FOR (c:Chunk) ON (c.doc_id);",
        "CREATE INDEX chunk_effective_date_idx IF NOT EXISTS FOR (c:Chunk) ON (c.effective_date);",
        "CREATE INDEX chunk_expiration_date_idx IF NOT EXISTS FOR (c:Chunk) ON (c.expiration_date);",
        "CREATE INDEX doc_official_number_idx IF NOT EXISTS FOR (d:Document) ON (d.official_number);",
    ]

    # 6. Chỉ mục Vector (Dense Vector Index 1024 chiều - Cosine)
    VECTOR_INDEXES: List[str] = [
        "CREATE VECTOR INDEX chunk_vector_idx IF NOT EXISTS FOR (c:Chunk) ON (c.dense_vector) "
        "OPTIONS {indexConfig: {`vector.dimensions`: 1024, `vector.similarity_function`: 'cosine'}};"
    ]

    # 7. Chỉ mục Fulltext Search (BM25 Keyword Search)
    FULLTEXT_INDEXES: List[str] = [
        "CREATE FULLTEXT INDEX chunk_fulltext_idx IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text] "
        "OPTIONS {indexConfig: {`fulltext.analyzer`: 'standard'}};",
        "CREATE FULLTEXT INDEX doc_fulltext_idx IF NOT EXISTS FOR (d:Document) ON EACH [d.title] "
        "OPTIONS {indexConfig: {`fulltext.analyzer`: 'standard'}};",
    ]

    # Tổng hợp tất cả các câu lệnh Index
    INDEXES: List[str] = RANGE_INDEXES + VECTOR_INDEXES + FULLTEXT_INDEXES

    @classmethod
    def apply_schema(cls, client) -> None:
        """
        Khởi tạo và áp dụng toàn bộ Constraints, Range Indexes, Vector Index và Fulltext Index vào Neo4j.

        Args:
            client: Đối tượng Neo4jClient đã mở kết nối.
        """
        print("📐 Đang khởi tạo Graph Schema, Constraints & Indexes cho Neo4j...")

        # 1. Tạo Constraints
        for cypher in cls.CONSTRAINTS:
            try:
                client.execute_query(cypher)
            except Exception as e:
                logger.warning(f"Cảnh báo khi tạo constraint: {e}")

        # 2. Tạo Range Indexes
        for cypher in cls.RANGE_INDEXES:
            try:
                client.execute_query(cypher)
            except Exception as e:
                logger.warning(f"Cảnh báo khi tạo range index: {e}")

        # 3. Tạo Vector Index
        for cypher in cls.VECTOR_INDEXES:
            try:
                client.execute_query(cypher)
                print("  ↳ ✓ Đã tạo Vector Index (1024D - Cosine).")
            except Exception as e:
                logger.warning(f"Cảnh báo khi tạo Vector Index: {e}")

        # 4. Tạo Fulltext Indexes
        for cypher in cls.FULLTEXT_INDEXES:
            try:
                client.execute_query(cypher)
                print("  ↳ ✓ Đã tạo Fulltext Index (BM25).")
            except Exception as e:
                logger.warning(f"Cảnh báo khi tạo Fulltext Index: {e}")

        print("✓ Đã khởi tạo thành công Graph Schema cho Neo4j.")

    @classmethod
    def get_schema_info(cls, client) -> Dict[str, Any]:
        """
        Đọc danh sách các Constraints và Indexes hiện có trong cơ sở dữ liệu Neo4j.

        Args:
            client: Đối tượng Neo4jClient.

        Returns:
            Dictionary chứa thông tin 'constraints' và 'indexes'.
        """
        constraints_info = client.execute_query("SHOW CONSTRAINTS;")
        indexes_info = client.execute_query("SHOW INDEXES;")
        return {
            "constraints": constraints_info,
            "indexes": indexes_info,
        }

