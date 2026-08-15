"""
Mô-đun graph: Lắp ráp và đóng gói đồ thị luồng công việc LangGraph Agentic RAG.

Sơ đồ luồng (Streamlined Workflow Diagram):
[START]
   │
   ▼
[understand_query]
   │
   ├─► (Ngoài Scope) ────────────────────────────────┐
   │                                                 │
   ├─► (Chưa đủ rõ)                                  |
   │         │                                       |
   │         ▼                                       |
   |   [clarify_information]                         │
   │        │                                        │
   ▼        ▼                                        │
[decompose_query]                                    │
   │                                                 │
   ▼                                                 │
[execute_tools] ◄───────────────────────┐            │
   │                                    │            │
   ▼                                    │            │
[check_sufficiency]                     │            │
   │                                    │            │
   ├─► (Thiếu & Lượt tra cứu < 2) ──────┘            │
   │                                                 │
   ▼                                                 |
[synthesize_answer] ◄────────────────────────────────┘
   │
 [END]
"""

import logging
from typing import Any, Dict

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (
    check_sufficiency_node,
    clarify_information_node,
    decompose_query_node,
    execute_tools_node,
    synthesize_answer_node,
    understand_query_node,
)
from src.agent.state import AgentState

logger = logging.getLogger(__name__)


# 1. Hàm rẽ nhánh sau nút understand_query (Đúng chuẩn 3 hướng)
def route_after_understand(state: AgentState) -> str:
    """
    Rẽ nhánh sau khi phân tích câu hỏi:
    - Nếu đã có clarification_response -> Chuyển ngay sang clarify_information để gộp.
    - Hướng 1: Ngoài phạm vi (is_in_scope = False) -> Chuyển thẳng tới synthesize_answer để từ chối.
    - Hướng 2: Thiếu thông tin (is_clear = False) -> Chuyển sang clarify_information để sinh câu hỏi làm rõ.
    - Hướng 3: Đầy đủ thông tin ngay từ đầu -> Chuyển tới decompose_query.
    """
    clar_resp = state.get("clarification_response")
    if clar_resp and str(clar_resp).strip():
        return "clarify_information"

    is_in_scope = state.get("is_in_scope", True)
    is_clear = state.get("is_clear", True)

    if not is_in_scope:
        return "synthesize_answer"
    elif not is_clear:
        return "clarify_information"
    else:
        return "decompose_query"


# 2. Hàm rẽ nhánh sau nút clarify_information
def route_after_clarify(state: AgentState) -> str:
    """
    Rẽ nhánh sau khi xử lý tại nút làm rõ thông tin:
    - Nếu đã gộp thông tin thành công (is_clear = True) -> Đi tiếp sang decompose_query để tra cứu.
    - Nếu vừa sinh câu hỏi làm rõ (is_clear = False) -> Dừng quy trình để trả câu hỏi cho người dùng.
    """
    if state.get("is_clear", False):
        return "decompose_query"
    else:
        return "END"


# 3. Hàm rẽ nhánh sau nút decompose_query
def route_after_decompose(state: AgentState) -> str:
    """
    Rẽ nhánh sau khi bóc tách truy vấn:
    - Nếu gặp lỗi hệ thống (sub_queries rỗng) -> Đến synthesize_answer để kết thúc.
    - Nếu thành công -> Đến execute_tools để tra cứu.
    """
    sub_queries = state.get("sub_queries", [])
    if not sub_queries:
        return "synthesize_answer"
    return "execute_tools"


# 4. Hàm rẽ nhánh sau nút check_sufficiency
def route_after_sufficiency(state: AgentState) -> str:
    """
    Kiểm tra độ đủ dữ liệu:
    - Nếu đã đủ dữ liệu HOẶC đã lặp đủ 2 lượt tra cứu -> Đến synthesize_answer.
    - Nếu còn thiếu dữ liệu & lượt tra cứu < 2 -> Quay lại execute_tools.
    """
    is_sufficient = state.get("is_sufficient", True)
    retrieval_count = state.get("retrieval_count", 1)

    if is_sufficient or retrieval_count >= 2:
        return "synthesize_answer"
    else:
        return "execute_tools"


def build_agent_graph():
    """
    Biên dịch và đóng gói StateGraph cho hệ thống Agentic Agent RAG.

    Returns:
        Đối tượng Runnable Agent Workflow đã biên dịch thành công.
    """
    workflow = StateGraph(AgentState)

    # 1. Khai báo tất cả các Nút (Nodes)
    workflow.add_node("understand_query", understand_query_node)
    workflow.add_node("clarify_information", clarify_information_node)
    workflow.add_node("decompose_query", decompose_query_node)
    workflow.add_node("execute_tools", execute_tools_node)
    workflow.add_node("check_sufficiency", check_sufficiency_node)
    workflow.add_node("synthesize_answer", synthesize_answer_node)

    # 2. Thiết lập Cạnh bắt đầu và Cạnh điều kiện
    workflow.add_edge(START, "understand_query")

    # Rẽ nhánh sau understand_query
    workflow.add_conditional_edges(
        "understand_query",
        route_after_understand,
        {
            "synthesize_answer": "synthesize_answer",
            "clarify_information": "clarify_information",
            "decompose_query": "decompose_query",
        },
    )

    # Rẽ nhánh sau clarify_information (Dừng chờ phản hồi hoặc Tiếp tục tra cứu)
    workflow.add_conditional_edges(
        "clarify_information",
        route_after_clarify,
        {
            "decompose_query": "decompose_query",
            "END": END,
        },
    )

    # Rẽ nhánh sau decompose_query (Tiếp tục tra cứu hoặc Báo lỗi)
    workflow.add_conditional_edges(
        "decompose_query",
        route_after_decompose,
        {
            "synthesize_answer": "synthesize_answer",
            "execute_tools": "execute_tools",
        },
    )

    # Từ execute_tools ➔ check_sufficiency
    workflow.add_edge("execute_tools", "check_sufficiency")

    # Rẽ nhánh sau check_sufficiency (Lặp tối đa 2 lần tra cứu từ đầu)
    workflow.add_conditional_edges(
        "check_sufficiency",
        route_after_sufficiency,
        {
            "synthesize_answer": "synthesize_answer",
            "execute_tools": "execute_tools",
        },
    )

    # Từ synthesize_answer ➔ END
    workflow.add_edge("synthesize_answer", END)

    app = workflow.compile()
    logger.info("✓ Lắp ráp và biên dịch thành công Đồ thị Agentic RAG Workflow tinh gọn.")
    return app


# Khởi tạo sẵn instance ứng dụng cho toàn hệ thống
agent_app = build_agent_graph()
app = agent_app

