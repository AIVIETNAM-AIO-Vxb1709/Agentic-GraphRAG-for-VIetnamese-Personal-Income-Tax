"""
Mô-đun hybrid: Truy vấn kết hợp Dense Vector (BGE-M3 1024D) và BM25 Fulltext qua RRF.

Tính năng:
1. Tích hợp bộ lọc thời gian thực tế `resolved_date` ngay trong câu lệnh Cypher (Pre-filtering).
2. Xếp hạng hợp nhất không phụ thuộc thang điểm bằng thuật toán RRF (Reciprocal Rank Fusion, k=60).
3. Mặc định trả về Top 2 kết quả tối ưu nhất cho mỗi sub-query.
"""

import logging
from typing import Any, Dict, List, Optional

from src.database.neo4j_client import Neo4jClient
from src.ingestion.embedder import LegalEmbedder

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Truy vấn kết hợp Hybrid Search (Vector 1024D + BM25 Fulltext + RRF) trên Neo4j."""

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        embedder: Optional[LegalEmbedder] = None,
        rrf_k: int = 60,
    ) -> None:
        """
        Khởi tạo HybridRetriever.

        Args:
            neo4j_client: Đối tượng Neo4jClient kết nối database.
            embedder: Đối tượng LegalEmbedder tạo vector 1024 chiều.
            rrf_k: Hằng số làm mượt RRF (mặc định 60).
        """
        self.client = neo4j_client or Neo4jClient()
        self.embedder = embedder or LegalEmbedder()
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        resolved_date: str,
        top_k: int = 2,
        fetch_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Thực hiện tìm kiếm Hybrid Search có lọc hiệu lực thời gian.

        Args:
            query: Câu truy vấn tìm kiếm.
            resolved_date: Mốc ngày thực tế để lọc hiệu lực (YYYY-MM-DD).
            top_k: Số lượng kết quả tốt nhất trả về (mặc định 2).
            fetch_k: Số lượng ứng viên lấy ra từ mỗi nhánh Vector/BM25 trước khi RRF.

        Returns:
            Danh sách các Chunk tài liệu kèm điểm số RRF và trích dẫn văn bản.
        """
        query_text = query.strip()
        if not query_text:
            return []

        # 1. Tạo vector nhúng cho câu truy vấn
        query_vector = self.embedder.embed_query(query_text)

        # 2. Truy vấn Vector Search có lọc hiệu lực thời gian trên Chunk & lấy kèm Node Document cha
        vector_cypher = """
        CALL db.index.vector.queryNodes('chunk_vector_idx', $fetch_k, $query_vector)
        YIELD node AS c, score AS vector_score
        WHERE (c.effective_date IS NULL OR c.effective_date <= $resolved_date)
          AND (c.expiration_date IS NULL OR c.expiration_date > $resolved_date)
        MATCH (c)-[:BELONGS_TO]->(d:Document)
        RETURN c.chunk_id AS chunk_id,
               c.doc_id AS doc_id,
               c.official_number AS official_number,
               c.text AS text,
               c.levels AS levels,
               c.effective_date AS effective_date,
               c.expiration_date AS expiration_date,
               d.title AS doc_title,
               d.doc_type AS doc_type,
               d.effective_date AS doc_effective_date,
               d.expiration_date AS doc_expiration_date,
               vector_score
        ORDER BY vector_score DESC
        LIMIT $fetch_k
        """

        # 3. Truy vấn BM25 Fulltext Search có lọc hiệu lực thời gian trên Chunk & lấy kèm Node Document cha
        clean_ft_query = " ".join([w for w in query_text.replace("'", "").replace('"', "").split() if len(w) > 1])
        fulltext_cypher = """
        CALL db.index.fulltext.queryNodes('chunk_fulltext_idx', $ft_query)
        YIELD node AS c, score AS bm25_score
        WHERE (c.effective_date IS NULL OR c.effective_date <= $resolved_date)
          AND (c.expiration_date IS NULL OR c.expiration_date > $resolved_date)
        MATCH (c)-[:BELONGS_TO]->(d:Document)
        RETURN c.chunk_id AS chunk_id,
               c.doc_id AS doc_id,
               c.official_number AS official_number,
               c.text AS text,
               c.levels AS levels,
               c.effective_date AS effective_date,
               c.expiration_date AS expiration_date,
               d.title AS doc_title,
               d.doc_type AS doc_type,
               d.effective_date AS doc_effective_date,
               d.expiration_date AS doc_expiration_date,
               bm25_score
        ORDER BY bm25_score DESC
        LIMIT $fetch_k
        """

        with self.client as client:
            # Chạy truy vấn Vector
            try:
                vector_results = client.execute_query(
                    vector_cypher,
                    parameters={
                        "query_vector": query_vector,
                        "resolved_date": resolved_date,
                        "fetch_k": fetch_k,
                    },
                )
            except Exception as e:
                logger.warning(f"Lỗi truy vấn Vector Index: {e}")
                vector_results = []

            # Chạy truy vấn Fulltext BM25
            try:
                bm25_results = client.execute_query(
                    fulltext_cypher,
                    parameters={
                        "ft_query": clean_ft_query,
                        "resolved_date": resolved_date,
                        "fetch_k": fetch_k,
                    },
                )
            except Exception as e:
                logger.warning(f"Lỗi truy vấn Fulltext Index: {e}")
                bm25_results = []

        # 4. Hợp nhất thứ hạng RRF (Reciprocal Rank Fusion)
        chunk_map: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}

        for rank, item in enumerate(vector_results):
            cid = item["chunk_id"]
            chunk_map[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank + 1))

        for rank, item in enumerate(bm25_results):
            cid = item["chunk_id"]
            chunk_map[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank + 1))

        # 5. Sắp xếp theo điểm RRF và lấy đúng Top-K (Mặc định 2)
        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        final_results: List[Dict[str, Any]] = []

        for cid, score in sorted_chunks[:top_k]:
            item = chunk_map[cid]
            formatted_item = {
                "chunk_id": item.get("chunk_id"),
                "doc_id": item.get("doc_id"),
                "text": item.get("text"),
                "effective_date": item.get("effective_date"),
                "expiration_date": item.get("expiration_date"),
                "parent_document": {
                    "doc_id": item.get("doc_id"),
                    "title": item.get("doc_title"),
                },
            }
            final_results.append(formatted_item)

        logger.info(f"✓ Hybrid Search hoàn tất cho '{query_text}': lấy được {len(final_results)} chunks kèm Node Document cha (Top {top_k})")
        return final_results
