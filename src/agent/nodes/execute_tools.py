# -*- coding: utf-8 -*-

"""
Mô-đun execute_tools: Nút 3 trong luồng Agentic PIT.

Chức năng:
- Điều phối thực thi các công cụ tra cứu tri thức dựa trên câu hỏi con (sub-queries) và trích dẫn (citations):
  1. `exact_citation_lookup_tool`: Gọi lẻ khi có `citations` (trả về Doc { chunks }).
  2. `hybrid_search_tool` + `graph_expansion_tool`: Với mỗi `sub_query`, luôn kết hợp Hybrid Search và tự động mở rộng 1-hop Graph Expansion.
  3. `graph_expansion_tool`: Có thể gọi lẻ độc lập khi cần mở rộng từ danh sách chunk đã có.
- Gom nhóm và định dạng đầu ra phân cấp Document { chunks [ { expanded_references: [ Doc { chunks } ] } ] }:
  - Tối ưu ngữ cảnh tối đa cho LLM (chỉ giữ doc_id và title cho Document, ngày tháng lưu tại Chunk).
  - Khử trùng lặp trên tập `chunk_id` gốc (không tính các hop mở rộng).
- Cập nhật danh sách tài liệu chuẩn hóa vào `state["retrieved_docs"]` và tăng `retrieval_count`.
"""

import logging
from typing import Any, Dict, List, Set

from src.agent.state import AgentState
from src.agent.tools import AgentTools

logger = logging.getLogger(__name__)

# Khởi tạo công cụ dùng chung
tools = AgentTools()


def execute_tools_node(state: AgentState) -> Dict[str, Any]:
    """
    Nút 3: Thực thi tra cứu theo sub-queries, tự động ghép nối Hybrid + Graph Expansion,
    khử trùng lặp chunks gốc và đóng gói theo định dạng phân cấp Document { chunks }.

    Args:
        state: Trạng thái hiện tại của Agent.

    Returns:
        Dictionary cập nhật 'retrieved_docs' (danh sách Document phân cấp) và 'retrieval_count'.
    """
    citations: List[Dict[str, Any]] = state.get("citations", [])
    sub_queries: List[str] = state.get("sub_queries", [])
    resolved_date: str = state.get("resolved_date", "")
    current_count: int = state.get("retrieval_count", 0) + 1

    logger.info(f"--- NODE 3 [execute_tools]: Bắt đầu tra cứu dữ liệu phân cấp (Lượt {current_count}/2) ---")

    # Bản đồ lưu trữ các Document gốc: doc_id -> { doc metadata, chunks_map: chunk_id -> chunk_data }
    root_docs_map: Dict[str, Dict[str, Any]] = {}
    seen_root_chunk_ids: Set[str] = set()

    # Khôi phục các chunk gốc đã có từ vòng lặp trước (nếu là vòng lặp 2)
    for doc in state.get("retrieved_docs", []):
        doc_id = doc.get("doc_id")
        if not doc_id:
            continue
        if doc_id not in root_docs_map:
            root_docs_map[doc_id] = {
                "doc_id": doc_id,
                "title": doc.get("title"),
                "chunks": {},
            }
        for ch in doc.get("chunks", []):
            cid = ch.get("chunk_id")
            if cid:
                seen_root_chunk_ids.add(cid)
                root_docs_map[doc_id]["chunks"][cid] = ch

    # =========================================================================
    # 1. GỌI LẺ: EXACT CITATION LOOKUP (NẾU CÓ CITATIONS)
    # =========================================================================
    if citations:
        logger.info(f"📍 Có {len(citations)} trích dẫn đích danh ➔ Gọi lẻ exact_citation_lookup_tool...")
        for cit in citations:
            doc_id = cit.get("doc_identifier")
            art_num = cit.get("article_number")
            clause_num = cit.get("clause_number")
            point_id = cit.get("point_id")

            exact_doc_results = tools.exact_citation_lookup_tool(
                doc_identifier=doc_id,
                article_number=art_num,
                clause_number=clause_num,
                point_id=point_id,
                limit=10,
            )
            for d in exact_doc_results:
                did = d.get("doc_id")
                if not did:
                    continue
                if did not in root_docs_map:
                    root_docs_map[did] = {
                        "doc_id": did,
                        "title": d.get("title"),
                        "chunks": {},
                    }
                for ch in d.get("chunks", []):
                    cid = ch.get("chunk_id")
                    if cid and cid not in seen_root_chunk_ids:
                        seen_root_chunk_ids.add(cid)
                        root_docs_map[did]["chunks"][cid] = ch

    # =========================================================================
    # 2. GỌI KẾT HỢP: HYBRID SEARCH LUÔN ĐI KÈM GRAPH EXPANSION CHO MỖI SUB-QUERY
    # =========================================================================
    if sub_queries:
        logger.info(f"🔍 Xử lý {len(sub_queries)} sub-queries qua luồng [Hybrid Search + Graph Expansion]...")
        for idx, sq in enumerate(sub_queries, 1):
            logger.info(f"  ➜ Sub-query {idx}/{len(sub_queries)}: '{sq}'")

            # 2.1: Gọi Hybrid Search (trả về danh sách Document chứa Top 2 Chunks)
            hb_doc_results = tools.hybrid_search_tool(
                query=sq,
                resolved_date=resolved_date,
                top_k=2,
            )

            current_sq_chunk_ids: List[str] = []
            for d in hb_doc_results:
                did = d.get("doc_id")
                if not did:
                    continue
                if did not in root_docs_map:
                    root_docs_map[did] = {
                        "doc_id": did,
                        "title": d.get("title"),
                        "chunks": {},
                    }
                for ch in d.get("chunks", []):
                    cid = ch.get("chunk_id")
                    if cid:
                        current_sq_chunk_ids.append(cid)
                        if cid not in seen_root_chunk_ids:
                            seen_root_chunk_ids.add(cid)
                            root_docs_map[did]["chunks"][cid] = ch

            # 2.2: Luôn tự động mở rộng 1-hop Graph Expansion từ các Chunks vừa tìm được
            if current_sq_chunk_ids:
                exp_results = tools.graph_expansion_tool(
                    source_chunk_ids=current_sq_chunk_ids,
                    resolved_date=resolved_date,
                )
                for exp_item in exp_results:
                    src_cid = exp_item.get("source_chunk_id")
                    expanded_docs = exp_item.get("expanded_documents", [])
                    # Tìm chunk gốc tương ứng trong root_docs_map để đính kèm expanded_references
                    for d_val in root_docs_map.values():
                        if src_cid in d_val["chunks"]:
                            target_chunk = d_val["chunks"][src_cid]
                            if "expanded_references" not in target_chunk:
                                target_chunk["expanded_references"] = []
                            target_chunk["expanded_references"].extend(expanded_docs)

    # =========================================================================
    # 3. ĐÓNG GÓI DANH SÁCH TÀI LIỆU PHÂN CẤP HOÀN CHỈNH CHO CHECK_SUFFICIENCY
    # =========================================================================
    final_retrieved_docs: List[Dict[str, Any]] = []
    total_root_chunks = 0
    total_expanded_chunks = 0

    for did, d_data in root_docs_map.items():
        chunk_list = list(d_data["chunks"].values())
        if chunk_list:
            total_root_chunks += len(chunk_list)
            for c in chunk_list:
                for exp_d in c.get("expanded_references", []):
                    total_expanded_chunks += len(exp_d.get("chunks", []))

            final_retrieved_docs.append(
                {
                    "doc_id": d_data["doc_id"],
                    "title": d_data["title"],
                    "chunks": chunk_list,
                }
            )

    logger.info(
        f"✓ Đóng gói phân cấp Document: {len(final_retrieved_docs)} Documents chứa "
        f"{total_root_chunks} Chunks gốc (độc nhất) và {total_expanded_chunks} Chunks mở rộng dẫn chiếu."
    )
    logger.info(
        f"--- NODE 3 [execute_tools]: Hoàn tất lượt {current_count}/2 ➔ Sẵn sàng cho check_sufficiency ---"
    )

    return {
        "retrieved_docs": final_retrieved_docs,
        "retrieval_count": current_count,
    }
