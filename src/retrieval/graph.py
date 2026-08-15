"""
Mô-đun graph: Truy vấn tra cứu chính xác theo thuộc tính (Exact Property Lookup) và Mở rộng quan hệ 1-Hop trên Neo4j Graph.

Tính năng:
1. `exact_citation_lookup`: Tra cứu đích danh số hiệu văn bản (38/2019/QH14...), tiêu đề và cấp độ Điều/Khoản theo đúng thuộc tính lưu trữ.
2. `expand_1_hop`: Mở rộng quan hệ pháp lý 1-hop (:REFERENCES, :GUIDED_BY, :IMPLEMENTED_BY, :AMENDED_BY, :REPLACED_BY) có lọc thời gian hiệu lực `resolved_date`.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set

from src.database.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


class GraphRetriever:
    """Truy vấn đồ thị tri thức pháp luật trên Neo4j."""

    def __init__(self, neo4j_client: Optional[Neo4jClient] = None) -> None:
        """
        Khởi tạo GraphRetriever.

        Args:
            neo4j_client: Đối tượng Neo4jClient kết nối database.
        """
        self.client = neo4j_client or Neo4jClient()

    def exact_citation_lookup(
        self,
        doc_identifier: Optional[str] = None,
        article_number: Optional[str] = None,
        clause_number: Optional[str] = None,
        point_id: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Tra cứu chính xác theo số hiệu văn bản, tiêu đề, số Điều, Khoản, và Điểm luật.
        (Không lọc thời gian - tìm kiếm chính xác theo thuộc tính văn bản).

        Args:
            doc_identifier: Số hiệu (38/2019/QH14, 68/2026/NĐ-CP...) hoặc tên văn bản.
            article_number: Số điều luật (ví dụ: "19", "6", "2").
            clause_number: Số khoản luật (ví dụ: "2", "1").
            point_id: Tên điểm luật (ví dụ: "a", "b", "c").
            limit: Số lượng kết quả tối đa (mặc định 10).

        Returns:
            Danh sách các Chunk / Điều luật khớp chính xác theo định dạng chuẩn.
        """
        if not doc_identifier and not article_number and not clause_number and not point_id:
            return []

        # 1. Truy vấn lấy toàn bộ các Chunks thuộc Document và Điều luật được yêu cầu (Không lọc ngày)
        cypher = """
        MATCH (c:Chunk)-[:BELONGS_TO]->(d:Document)
        WHERE ($doc_id IS NULL 
               OR d.doc_id = $doc_id 
               OR d.official_number = $doc_id 
               OR d.title CONTAINS $doc_id
               OR d.official_number CONTAINS $doc_id)
          AND ($art_num IS NULL 
               OR c.chunk_id ENDS WITH $art_num_end
               OR c.chunk_id CONTAINS $art_num_mid
               OR c.levels CONTAINS $art_level_pattern
               OR c.text CONTAINS $art_num_keyword)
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
               d.expiration_date AS doc_expiration_date
        ORDER BY c.chunk_id ASC
        """

        doc_clean = str(doc_identifier).strip() if doc_identifier else None
        art_clean = str(article_number).strip() if article_number else None
        clause_clean = str(clause_number).strip() if clause_number else None
        point_clean = str(point_id).strip() if point_id else None

        art_num_end = f"_A{art_clean}" if art_clean else None
        art_num_mid = f"_A{art_clean}_" if art_clean else None
        art_level_pattern = f'"article": {art_clean}' if art_clean else None
        art_keyword = f"Điều {art_clean}." if art_clean else (f"Điều {art_clean}" if art_clean else None)

        def format_output_dict(r: Dict[str, Any]) -> Dict[str, Any]:
            """Chuẩn hóa dictionary trả về theo đúng cấu trúc yêu cầu."""
            return {
                "chunk_id": r.get("chunk_id"),
                "doc_id": r.get("doc_id"),
                "text": r.get("text"),
                "effective_date": r.get("effective_date"),
                "expiration_date": r.get("expiration_date"),
                "parent_document": {
                    "doc_id": r.get("doc_id"),
                    "title": r.get("doc_title"),
                },
            }

        with self.client as client:
            try:
                raw_results = client.execute_query(
                    cypher,
                    parameters={
                        "doc_id": doc_clean,
                        "art_num": art_clean,
                        "art_num_end": art_num_end,
                        "art_num_mid": art_num_mid,
                        "art_level_pattern": art_level_pattern,
                        "art_num_keyword": art_keyword,
                    },
                )

                if not raw_results:
                    logger.info(f"Exact Citation Lookup: Không tìm thấy chunk nào cho doc='{doc_clean}', art='{art_clean}'")
                    return []

                # 2. Xử lý so khớp thứ bậc từ trên xuống (Hierarchical Drill-Down):
                # Trường hợp A: Yêu cầu cả Khoản và Điểm cụ thể (ví dụ Điểm a Khoản 2)
                if clause_clean and point_clean:
                    point_matched = [
                        r for r in raw_results
                        if (
                            f"Điểm {point_clean}" in r.get("text", "") or f"điểm {point_clean}" in r.get("text", "") or f"{point_clean})" in r.get("text", "")
                        ) and (
                            f"Khoản {clause_clean}" in r.get("text", "") or f"khoản {clause_clean}" in r.get("text", "") or f"_C{clause_clean}" in r.get("chunk_id", "")
                        )
                    ]
                    if point_matched:
                        logger.info(f"✓ Khớp sâu đến Điểm {point_clean} Khoản {clause_clean} Điều {art_clean}: {len(point_matched)} chunks")
                        return [format_output_dict(r) for r in point_matched[:limit]]

                # Trường hợp B: Yêu cầu Điểm cụ thể
                if point_clean:
                    point_matched = [
                        r for r in raw_results
                        if f"Điểm {point_clean}" in r.get("text", "") or f"điểm {point_clean}" in r.get("text", "") or f"{point_clean})" in r.get("text", "")
                    ]
                    if point_matched:
                        logger.info(f"✓ Khớp sâu đến Điểm {point_clean} Điều {art_clean}: {len(point_matched)} chunks")
                        return [format_output_dict(r) for r in point_matched[:limit]]

                # Trường hợp C: Yêu cầu Khoản cụ thể
                if clause_clean:
                    clause_matched = [
                        r for r in raw_results
                        if f"Khoản {clause_clean}" in r.get("text", "") or f"khoản {clause_clean}" in r.get("text", "") or f"_C{clause_clean}" in r.get("chunk_id", "")
                    ]
                    if clause_matched:
                        logger.info(f"✓ Khớp sâu đến Khoản {clause_clean} Điều {art_clean}: {len(clause_matched)} chunks")
                        return [format_output_dict(r) for r in clause_matched[:limit]]

                # Trường hợp D: Yêu cầu cấp Điều (không có khoản/điểm) HOẶC không tìm thấy chunk con riêng biệt
                # ➔ Gom toàn bộ các chunk con thuộc Điều đó về để giữ trọn vẹn ngữ cảnh
                logger.info(f"✓ Gom toàn bộ {len(raw_results)} chunks thuộc Điều {art_clean} (hoặc doc '{doc_clean}')")
                return [format_output_dict(r) for r in raw_results[:limit]]

            except Exception as e:
                logger.error(f"Lỗi khi thực hiện exact_citation_lookup: {e}")
                return []

    def expand_1_hop(
        self,
        source_chunk_ids: Optional[List[str]] = None,
        resolved_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Mở rộng quan hệ pháp lý đúng 1-hop từ các Node Chunk nguồn (không giới hạn số lượng mở rộng).

        Quy trình:
        1. Từ các Chunk nguồn, mở rộng 1-hop qua :REFERENCES để lấy tất cả các Chunk đích được dẫn chiếu (còn hiệu lực tại resolved_date).
        2. Tự động đối chiếu quan hệ pháp lý (:GUIDED_BY, :IMPLEMENTED_BY, :AMENDED_BY, :REPLACED_BY) giữa Node Document cha nguồn và Node Document cha đích để gán vào `relation_type`.

        Args:
            source_chunk_ids: Danh sách chunk_id nguồn đã thu thập được từ Hybrid/Exact Lookup.
            resolved_date: Mốc ngày thực tế để lọc hiệu lực (YYYY-MM-DD).

        Returns:
            Dictionary chứa 'expanded_chunks': danh sách các Chunk được dẫn chiếu đến (kèm relation_type giữa 2 doc cha và parent_document).
        """
        source_chunks = source_chunk_ids or []
        if not source_chunks:
            return {"expanded_chunks": []}

        expanded_chunks: List[Dict[str, Any]] = []

        with self.client as client:
            # Mở rộng 1-hop từ Chunk qua :REFERENCES và đối chiếu quan hệ giữa 2 Document cha
            chunk_ref_cypher = """
            MATCH (c:Chunk)-[r:REFERENCES]->(target:Chunk)
            WHERE c.chunk_id IN $chunk_ids
              AND ($resolved_date IS NULL
                   OR ((target.effective_date IS NULL OR target.effective_date <= $resolved_date)
                       AND (target.expiration_date IS NULL OR target.expiration_date > $resolved_date)))
            MATCH (c)-[:BELONGS_TO]->(d_src:Document)
            MATCH (target)-[:BELONGS_TO]->(d_target:Document)
            OPTIONAL MATCH (d_src)-[r_doc:GUIDED_BY|IMPLEMENTED_BY|AMENDED_BY|REPLACED_BY]-(d_target)
            RETURN target.chunk_id AS chunk_id,
                   target.doc_id AS doc_id,
                   target.official_number AS official_number,
                   target.text AS text,
                   target.levels AS levels,
                   target.effective_date AS effective_date,
                   target.expiration_date AS expiration_date,
                   d_target.title AS doc_title,
                   d_target.effective_date AS doc_effective_date,
                   d_target.expiration_date AS doc_expiration_date,
                   type(r_doc) AS doc_relation_type,
                   type(r) AS chunk_relation_type,
                   c.chunk_id AS source_id
            """
            try:
                ref_res = client.execute_query(
                    chunk_ref_cypher,
                    parameters={
                        "chunk_ids": source_chunks,
                        "resolved_date": resolved_date,
                    },
                )
                for item in ref_res:
                    # Quan hệ giữa 2 doc cha, nếu cùng doc hoặc không có cạnh doc thì lấy quan hệ REFERENCES
                    rel_type = item.get("doc_relation_type") or item.get("chunk_relation_type") or "REFERENCES"
                    formatted_chunk = {
                        "chunk_id": item.get("chunk_id"),
                        "doc_id": item.get("doc_id"),
                        "text": item.get("text"),
                        "effective_date": item.get("effective_date"),
                        "expiration_date": item.get("expiration_date"),
                        "relation_type": rel_type,
                        "source_chunk_id": item.get("source_id"),
                        "parent_document": {
                            "doc_id": item.get("doc_id"),
                            "title": item.get("doc_title"),
                        },
                    }
                    expanded_chunks.append(formatted_chunk)
            except Exception as e:
                logger.warning(f"Lỗi mở rộng quan hệ REFERENCES từ Chunk: {e}")

        logger.info(f"✓ Graph Expansion 1-hop hoàn tất: thu được {len(expanded_chunks)} chunks mở rộng kèm quan hệ doc cha")
        return {"expanded_chunks": expanded_chunks}
