# -*- coding: utf-8 -*-

"""
Mô-đun decompose_query: Nút 2 trong luồng Agentic Agent RAG.

Chức năng:
1. Nhận câu hỏi từ `combined_query` (nếu đã qua bước làm rõ) hoặc `original_query`.
2. Phân rã linh hoạt câu hỏi thành từ 2 đến 4 câu truy vấn con (sub-queries) giàu ngữ cảnh pháp lý, tùy thuộc vào độ phức tạp của nội dung.
3. Chuẩn bị các câu truy vấn con để sẵn sàng đưa vào các công cụ tìm kiếm (Hybrid Search & Graph Traversal).
4. Cơ chế Retry: Thử lại 2 lần (mỗi lần 10s) nếu gặp sự cố mạng trước khi fallback về câu hỏi hiện tại.
"""

import logging
import time
from typing import Any, Dict, List

from src.agent.state import AgentState
from src.generation.llm import GroqLLMClient
from src.generation.prompt import (
    DECOMPOSE_QUERY_SYSTEM_PROMPT,
    DECOMPOSE_QUERY_USER_PROMPT,
)

logger = logging.getLogger(__name__)

llm_client = GroqLLMClient()


def call_llm_with_retry(
    usr_prompt: str, sys_prompt: str, max_retries: int = 2, delay_seconds: float = 10.0
) -> Dict[str, Any]:
    """
    Gọi LLM Client với cơ chế thử lại nếu gặp lỗi kết nối.
    """
    for attempt in range(max_retries + 1):
        try:
            return llm_client.generate_json(usr_prompt, system_prompt=sys_prompt)
        except Exception as e:
            if attempt < max_retries:
                logger.warning(
                    f"⚠️ Lỗi gọi LLM API tại decompose_query (lần thử {attempt + 1}/{max_retries + 1}): {e}. "
                    f"Thử lại sau {delay_seconds} giây..."
                )
                time.sleep(delay_seconds)
            else:
                logger.error(f"❌ Không thể kết nối tới LLM API sau {max_retries + 1} lần thử: {e}")
                raise e


def decompose_query_node(state: AgentState) -> Dict[str, Any]:
    """
    Nút 2: Bóc tách câu hỏi thành từ 2 đến 4 chiều thông tin (sub-queries).

    Args:
        state: Trạng thái hiện tại của Agent.

    Returns:
        Dictionary cập nhật danh sách sub_queries cho AgentState.
    """
    query = str(state.get("combined_query") or state.get("original_query", "")).strip()
    resolved_date = state.get("resolved_date", "")
    topic = state.get("topic", "thue_tncn")
    entities = state.get("entities", [])

    logger.info(f"--- NODE 2 [decompose_query]: Bóc tách chiều thông tin cho: '{query}' (Mốc ngày: {resolved_date}) ---")

    if not query:
        return {"sub_queries": []}

    # 1. Chuẩn bị Prompt cho LLM
    sys_prompt = DECOMPOSE_QUERY_SYSTEM_PROMPT
    usr_prompt = DECOMPOSE_QUERY_USER_PROMPT.format(
        query=query,
        resolved_date=resolved_date or "áp dụng hiện hành 2025-2026",
        topic=topic,
        entities=", ".join(entities) if entities else "không xác định cụ thể",
    )

    # 2. Gọi LLM có cơ chế thử lại (2 lần, cách nhau 10s)
    try:
        llm_response = call_llm_with_retry(
            usr_prompt, sys_prompt, max_retries=2, delay_seconds=10.0
        )
    except Exception:
        error_msg = "Hệ thống đang gặp sự cố. Vui lòng thử lại sau giây lát."
        return {
            "sub_queries": [],
            "final_answer": error_msg,
        }

    # 3. Trích xuất và chuẩn hóa danh sách 1-4 sub_queries
    raw_sub_queries = llm_response.get("sub_queries")
    if isinstance(raw_sub_queries, list) and raw_sub_queries:
        sub_queries = [str(sq).strip() for sq in raw_sub_queries if str(sq).strip()]
    elif isinstance(raw_sub_queries, str) and raw_sub_queries.strip():
        sub_queries = [raw_sub_queries.strip()]
    else:
        sub_queries = [query]

    # Giới hạn linh hoạt tối đa 3 sub-queries
    sub_queries = sub_queries[:3]

    # 4. Trích xuất citations đích danh nếu có (doc_identifier, article_number, clause_number, point_id)
    raw_citations = llm_response.get("citations", [])
    clean_citations = []
    if isinstance(raw_citations, list):
        for c in raw_citations:
            if isinstance(c, dict):
                doc_id = c.get("doc_identifier")
                art_num = c.get("article_number")
                clause_num = c.get("clause_number")
                point_id = c.get("point_id")
                if doc_id or art_num or clause_num or point_id:
                    clean_citations.append(
                        {
                            "doc_identifier": str(doc_id).strip() if doc_id else None,
                            "article_number": str(art_num).strip() if art_num else None,
                            "clause_number": str(clause_num).strip() if clause_num else None,
                            "point_id": str(point_id).strip() if point_id else None,
                        }
                    )

    logger.info(
        f"--- NODE 2 [decompose_query]: Đã sinh {len(sub_queries)} sub-queries: {sub_queries} | Citations: {clean_citations} ---"
    )

    return {
        "sub_queries": sub_queries,
        "citations": clean_citations,
    }
