# -*- coding: utf-8 -*-

"""
Mô-đun synthesize_answer: Nút 5 (Nút cuối cùng) trong luồng Agentic PIT.

Chức năng:
- Tổng hợp và hoàn thiện câu trả lời giải đáp tư vấn pháp lý Thuế TNCN cho người dùng:
  1. Trường hợp Ngoài phạm vi (`not is_in_scope`): Đưa ra câu trả lời từ chối lịch sự, nêu rõ lý do từ `out_of_scope_reason` và định hướng phạm vi hỗ trợ.
  2. Trường hợp Trong phạm vi (`is_in_scope = True`): Đọc câu hỏi gốc + sub-queries + bằng chứng pháp lý (`retrieved_docs` phân cấp) để sinh câu trả lời hoàn chỉnh, chính xác, dẫn chiếu rõ ràng theo từng Điều/Khoản và Tên văn bản.
- Tích hợp cơ chế tự động thử lại (Retry 2 lần x 10s) khi gọi mô hình LLM.
"""

import logging
import time
from typing import Any, Dict, List

from src.agent.nodes.check_sufficiency import format_hierarchical_context_for_prompt
from src.agent.state import AgentState
from src.generation.llm import GroqLLMClient
from src.generation.prompt import (
    SYNTHESIZE_ANSWER_SYSTEM_PROMPT,
    SYNTHESIZE_ANSWER_USER_PROMPT,
)

logger = logging.getLogger(__name__)

llm_client = GroqLLMClient()


def call_llm_text_with_retry(
    usr_prompt: str, sys_prompt: str, max_retries: int = 2, delay_seconds: float = 10.0
) -> str:
    """
    Gọi LLM Client sinh văn bản trả lời với cơ chế thử lại nếu gặp lỗi kết nối (2 lần x 10s).
    """
    for attempt in range(max_retries + 1):
        try:
            return llm_client.generate(
                prompt=usr_prompt,
                system_prompt=sys_prompt,
                temperature=0.0,
                max_tokens=3072,
            )
        except Exception as e:
            if attempt < max_retries:
                logger.warning(
                    f"⚠️ Tạm gián đoạn kết nối LLM tại synthesize_answer (lần thử {attempt + 1}/{max_retries + 1}): {e}. "
                    f"Thử lại sau {delay_seconds} giây..."
                )
                time.sleep(delay_seconds)
            else:
                logger.error(f"❌ Không thể kết nối tới LLM API sau {max_retries + 1} lần thử: {e}")
                return (
                    "Xin lỗi, hệ thống đang gặp gián đoạn tạm thời khi kết nối tới mô hình xử lý ngôn ngữ. "
                    "Tuy nhiên, các căn cứ pháp lý đã được tra cứu thành công. Vui lòng thử lại sau giây lát."
                )


def synthesize_answer_node(state: AgentState) -> Dict[str, Any]:
    """
    Nút 5: Tổng hợp câu trả lời & Dẫn chiếu căn cứ pháp lý hoàn chỉnh.

    Args:
        state: Trạng thái hiện tại của Agent.

    Returns:
        Dictionary cập nhật 'final_answer'.
    """
    logger.info("--- NODE 5 [synthesize_answer]: Bắt đầu tổng hợp câu trả lời & dẫn chiếu căn cứ pháp lý ---")

    # =========================================================================
    # 1. TRƯỜNG HỢP CÂU HỎI NGOÀI PHẠM VI (OUT OF SCOPE)
    # =========================================================================
    if not state.get("is_in_scope", True):
        out_reason = (
            state.get("out_of_scope_reason")
            or "Câu hỏi không thuộc phạm vi tư vấn pháp luật Thuế Thu nhập cá nhân (Thuế TNCN) hoặc Quản lý thuế."
        )
        logger.info(f"🚫 Câu hỏi ngoài phạm vi: {out_reason}")
        return {
            "final_answer": (
                f"Xin lỗi, {out_reason}\n\n"
                "💡 **Phạm vi hỗ trợ của Trợ lý**:\n"
                "- Chính sách, biểu thuế, thu nhập chịu thuế/miễn thuế Thu nhập cá nhân (Thuế TNCN).\n"
                "- Giảm trừ gia cảnh, hồ sơ người phụ thuộc và các khoản giảm trừ hợp pháp.\n"
                "- Thủ tục, thời hạn kê khai thuế, quyết toán thuế TNCN cho cá nhân và hộ/cá nhân kinh doanh.\n"
                "- Quy định khấu trừ thuế, hoàn thuế và xử lý vi phạm pháp luật quản lý thuế TNCN tại Việt Nam."
            )
        }

    # =========================================================================
    # 2. TRƯỜNG HỢP TRONG PHẠM VI: ĐỌC CÂU HỎI + SUB-QUERIES + EVIDENCE ➔ SINH CÂU TRẢ LỜI
    # =========================================================================
    query = str(state.get("combined_query") or state.get("original_query", "")).strip()
    sub_queries = state.get("sub_queries", [])
    resolved_date = state.get("resolved_date", "")
    retrieved_docs = state.get("retrieved_docs", [])

    logger.info(
        f"📝 Tổng hợp câu hỏi: '{query}' | {len(sub_queries)} sub-queries | "
        f"{len(retrieved_docs)} Documents phân cấp | Mốc ngày: '{resolved_date}'"
    )

    # 3.1: Nếu hoàn toàn không tìm thấy văn bản phù hợp trong DB
    if not retrieved_docs:
        logger.warning("⚠️ Không tìm thấy văn bản pháp luật phù hợp trong cơ sở dữ liệu.")
        return {
            "final_answer": (
                f"Hiện tại trong cơ sở dữ liệu pháp luật Thuế TNCN chưa tìm thấy văn bản quy phạm pháp luật "
                f"nào khớp với câu hỏi: '{query}' tại mốc thời gian {resolved_date}. "
                "Vui lòng cung cấp thêm số hiệu văn bản hoặc làm rõ câu hỏi để hệ thống tra cứu chính xác hơn."
            )
        }

    # 3.2: Định dạng dữ liệu văn bản phân cấp (Evidence) và danh sách Sub-queries
    context_text = format_hierarchical_context_for_prompt(retrieved_docs)
    sub_queries_text = (
        "\n".join([f"{idx}. {sq}" for idx, sq in enumerate(sub_queries, 1)])
        if sub_queries
        else f"1. {query}"
    )

    user_prompt = SYNTHESIZE_ANSWER_USER_PROMPT.format(
        resolved_date=resolved_date,
        query=query,
        sub_queries=sub_queries_text,
        context=context_text,
    )

    # 3.3: Gọi LLM sinh câu trả lời
    final_answer = call_llm_text_with_retry(
        usr_prompt=user_prompt,
        sys_prompt=SYNTHESIZE_ANSWER_SYSTEM_PROMPT,
        max_retries=2,
        delay_seconds=10.0,
    )

    logger.info("✓ Hoàn thành tổng hợp câu trả lời cuối cùng cho người dùng.")
    return {"final_answer": final_answer}
