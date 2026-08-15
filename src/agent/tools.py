"""
Mô-đun tools: Đóng gói Bộ 3 Công cụ Tra cứu Chuyên dụng (3 Specialized Retrieval Tools) cho Agent.

Bao gồm:
1. `exact_citation_lookup_tool`: Tra cứu chính xác theo số hiệu, tiêu đề và số Điều/Khoản/Điểm luật trên Graph.
   Đầu ra: Cấu trúc phân cấp Document { chunks: [Chunk1, Chunk2, ...] }
2. `hybrid_search_tool`: Tra cứu ngữ nghĩa & từ khóa kết hợp (Vector 1024D + BM25 + RRF).
   Đầu ra: Cấu trúc phân cấp Document { chunks: [Top 2 Chunks] }
3. `graph_expansion_tool`: Mở rộng quan hệ pháp lý đúng 1-hop (:REFERENCES) từ các Chunk nguồn.
   Đầu ra: Cấu trúc phân cấp Source_Chunk { expanded_documents: [ Document(mở rộng) { chunks(mở rộng) } ] }
"""

import logging
from typing import Any, Dict, List, Optional

from src.retrieval.graph import GraphRetriever
from src.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)


def group_chunks_by_document(raw_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Hàm tiện ích gom các Chunks đơn lẻ theo từng Document cha để tránh lặp lại ngữ cảnh cho LLM.

    Args:
        raw_chunks: Danh sách các chunk có chứa 'parent_document'.

    Returns:
        Danh sách Document có cấu trúc { doc_id, title, chunks: [...] }
    """
    docs_map: Dict[str, Dict[str, Any]] = {}

    for c in raw_chunks:
        parent_doc = c.get("parent_document") or {}
        doc_id = parent_doc.get("doc_id") or c.get("doc_id")
        if not doc_id:
            continue

        if doc_id not in docs_map:
            docs_map[doc_id] = {
                "doc_id": doc_id,
                "title": parent_doc.get("title") or c.get("doc_title"),
                "chunks": [],
            }

        chunk_obj: Dict[str, Any] = {
            "chunk_id": c.get("chunk_id"),
            "text": c.get("text"),
            "effective_date": c.get("effective_date"),
            "expiration_date": c.get("expiration_date"),
        }
        if "relation_type" in c:
            chunk_obj["relation_type"] = c["relation_type"]

        docs_map[doc_id]["chunks"].append(chunk_obj)

    return list(docs_map.values())


class AgentTools:
    """Tập hợp các công cụ tra cứu cơ sở dữ liệu pháp luật cho Agent."""

    def __init__(
        self,
        hybrid_retriever: Optional[HybridRetriever] = None,
        graph_retriever: Optional[GraphRetriever] = None,
    ) -> None:
        """Khởi tạo AgentTools."""
        self.hybrid_retriever = hybrid_retriever or HybridRetriever()
        self.graph_retriever = graph_retriever or GraphRetriever()

    def exact_citation_lookup_tool(
        self,
        doc_identifier: Optional[str] = None,
        article_number: Optional[str] = None,
        clause_number: Optional[str] = None,
        point_id: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Tool 1: Tra cứu chính xác theo số hiệu văn bản, tiêu đề và số Điều, Khoản, Điểm luật.

        Args:
            doc_identifier: Số hiệu văn bản hoặc tên văn bản.
            article_number: Số điều luật (ví dụ: "19", "6", "2").
            clause_number: Số khoản luật (ví dụ: "2", "1").
            point_id: Tên điểm luật (ví dụ: "a", "b", "c").
            limit: Số lượng kết quả tối đa (mặc định 10).

        Returns:
            Danh sách các Document chứa danh sách chunks tương ứng.
        """
        logger.info(
            f"🔧 [Tool: exact_citation_lookup] doc='{doc_identifier}', art='{article_number}', clause='{clause_number}', point='{point_id}'"
        )
        raw_results = self.graph_retriever.exact_citation_lookup(
            doc_identifier=doc_identifier,
            article_number=article_number,
            clause_number=clause_number,
            point_id=point_id,
            limit=limit,
        )
        return group_chunks_by_document(raw_results)

    def hybrid_search_tool(
        self,
        query: str,
        resolved_date: str,
        top_k: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Tool 2: Tra cứu ngữ nghĩa và từ khóa kết hợp (Vector 1024D + BM25 Fulltext + RRF).

        Args:
            query: Câu truy vấn chi tiết.
            resolved_date: Mốc ngày thực tế để lọc hiệu lực.
            top_k: Số lượng kết quả tốt nhất (mặc định 2).

        Returns:
            Danh sách các Document chứa Top 2 chunks tài liệu có điểm RRF cao nhất.
        """
        logger.info(f"🔧 [Tool: hybrid_search (Top {top_k})] query='{query}', date='{resolved_date}'")
        raw_results = self.hybrid_retriever.search(
            query=query,
            resolved_date=resolved_date,
            top_k=top_k,
        )
        return group_chunks_by_document(raw_results)

    def graph_expansion_tool(
        self,
        source_chunk_ids: Optional[List[str]] = None,
        resolved_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Tool 3: Mở rộng quan hệ pháp lý đúng 1-hop từ các Node Chunk nguồn (không giới hạn số lượng mở rộng).

        Args:
            source_chunk_ids: Danh sách chunk_id nguồn.
            resolved_date: Mốc ngày thực tế để lọc hiệu lực.

        Returns:
            Danh sách phân cấp theo từng source_chunk_id:
            [ { source_chunk_id, expanded_documents: [ Document(mở rộng) { chunks(mở rộng) } ] } ]
        """
        logger.info(f"🔧 [Tool: graph_expansion (1-hop)] chunks={source_chunk_ids}, date='{resolved_date}'")
        raw_expansion = self.graph_retriever.expand_1_hop(
            source_chunk_ids=source_chunk_ids,
            resolved_date=resolved_date,
        )
        raw_chunks = raw_expansion.get("expanded_chunks", [])

        # Nhóm các expanded chunks theo source_chunk_id
        grouped_by_source: Dict[str, List[Dict[str, Any]]] = {}
        for c in raw_chunks:
            src_id = c.get("source_chunk_id") or "default"
            if src_id not in grouped_by_source:
                grouped_by_source[src_id] = []
            grouped_by_source[src_id].append(c)

        result: List[Dict[str, Any]] = []
        for src_id, target_chunks in grouped_by_source.items():
            result.append(
                {
                    "source_chunk_id": src_id,
                    "expanded_documents": group_chunks_by_document(target_chunks),
                }
            )

        return result
