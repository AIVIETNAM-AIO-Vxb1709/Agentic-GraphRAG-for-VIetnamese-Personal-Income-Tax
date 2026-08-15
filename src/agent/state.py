"""
Mô-đun state: Khai báo AgentState cho LangGraph StateGraph.

Quản lý toàn bộ trạng thái trong quy trình Agentic Agent RAG:
- Câu hỏi gốc (original_query) và câu phản hồi làm rõ (clarification_response).
- Câu hỏi kết hợp sau gộp (combined_query).
- Ý định (intent), Thực thể (entities), Mốc thời gian thực tế (resolved_date), Chủ đề (topic).
- Thẩm định Scope (is_in_scope, out_of_scope_reason).
- Đánh giá độ rõ ràng (is_clear, missing_information, clarification_question).
- Các chiều thông tin phân rã (sub_queries).
- Kết quả tra cứu từ Neo4j (retrieved_docs).
- Đếm số lượt tra cứu (retrieval_count) & Đánh giá độ đủ/mâu thuẫn (is_sufficient).
- Câu trả lời hoàn chỉnh cuối cùng (final_answer).
"""

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """Trạng thái dữ liệu luồng công việc Agentic Agent trong LangGraph."""

    # Câu hỏi và phản hồi từ người dùng
    original_query: str
    clarification_response: Optional[str]
    combined_query: str

    # Kết quả phân tích nhu cầu & thẩm định phạm vi (Node 1: understand_query)
    intent: Optional[str]
    entities: List[str]
    resolved_date: Optional[str]  # Mốc thời gian ngày thực tế chuẩn (VD: '2026-08-14' hoặc '2025-12-31')
    topic: Optional[str]
    is_in_scope: bool
    out_of_scope_reason: Optional[str]
    is_clear: bool
    missing_information: List[str]
    clarification_question: Optional[str]

    # Bóc tách chiều thông tin & Tra cứu (Node 2 & Node 3)
    sub_queries: List[str]
    citations: List[Dict[str, Any]]  # Danh sách trích dẫn đích danh nếu có (doc_identifier, article_number)
    retrieved_docs: List[Dict[str, Any]]
    retrieval_count: int

    # Đánh giá & Tổng hợp (Node 4 & Node 5)
    is_sufficient: bool
    missing_aspects: List[str]
    contradiction_notes: Optional[str]
    contradictions: List[str]
    final_answer: str
