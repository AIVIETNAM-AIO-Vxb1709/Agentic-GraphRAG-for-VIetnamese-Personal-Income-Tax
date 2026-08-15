# -*- coding: utf-8 -*-

"""
Mô-đun clarify_information: Nút làm rõ thông tin trong luồng Agentic Agent RAG.

Chức năng 2 giai đoạn:
1. Giai đoạn 1 (Chưa có phản hồi):
   - Nhận câu hỏi gốc (`original_query`) và các thông tin còn thiếu (`missing_information`).
   - Gọi LLM sinh câu hỏi làm rõ lịch sự, trực diện kèm 2-4 phương án lựa chọn giả định thực tế + 1 tùy chọn nhập khác.
   - Gán vào `clarification_question` và `final_answer` để hiển thị cho người dùng.
2. Giai đoạn 2 (Đã có phản hồi từ người dùng):
   - Kết hợp `original_query` + `clarification_response` thành `combined_query` hoàn chỉnh.
   - Đặt `is_clear = True` để chuẩn bị sang node `decompose_query` bóc tách từ khóa và tra cứu.
"""

import logging
import time
from typing import Any, Dict, List, Optional

from src.agent.state import AgentState
from src.generation.llm import GroqLLMClient
from src.generation.prompt import (
    CLARIFY_GENERATION_SYSTEM_PROMPT,
    CLARIFY_GENERATION_USER_PROMPT,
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
                    f"⚠️ Lỗi gọi LLM API tại clarify_information (lần thử {attempt + 1}/{max_retries + 1}): {e}. "
                    f"Thử lại sau {delay_seconds} giây..."
                )
                time.sleep(delay_seconds)
            else:
                logger.error(f"❌ Không thể kết nối tới LLM API sau {max_retries + 1} lần thử: {e}")
                raise e


def clarify_information_node(state: AgentState) -> Dict[str, Any]:
    """
    Nút làm rõ thông tin:
    - Nếu chưa có `clarification_response`: Sinh câu hỏi làm rõ kèm danh sách lựa chọn gợi ý.
    - Nếu đã có `clarification_response`: Gộp `original_query` và `clarification_response` thành `combined_query`.

    Args:
        state: Trạng thái hiện tại của Agent.

    Returns:
        Dictionary chứa các trường cập nhật cho AgentState.
    """
    original_query = str(state.get("original_query", "")).strip()
    clarification_response = state.get("clarification_response")
    missing_info = state.get("missing_information", [])
    topic = state.get("topic", "thue_tncn")

    # =========================================================================
    # GIAI ĐOẠN 2: Người dùng đã phản hồi câu hỏi làm rõ
    # =========================================================================
    if clarification_response and str(clarification_response).strip():
        resp_text = str(clarification_response).strip()
        combined_query = f"{original_query} (Thông tin làm rõ: {resp_text})"
        logger.info(f"--- NODE [clarify_information]: Đã gộp thông tin thành công -> '{combined_query}' ---")

        return {
            "combined_query": combined_query,
            "is_clear": True,
            "missing_information": [],
        }

    # =========================================================================
    # GIAI ĐOẠN 1: Chưa có phản hồi -> Sinh câu hỏi làm rõ kèm gợi ý chọn nhanh
    # =========================================================================
    logger.info(f"--- NODE [clarify_information]: Sinh câu hỏi làm rõ cho '{original_query}' (Thiếu: {missing_info}) ---")

    sys_prompt = CLARIFY_GENERATION_SYSTEM_PROMPT
    usr_prompt = CLARIFY_GENERATION_USER_PROMPT.format(
        query=original_query,
        topic=topic,
        missing_info=", ".join(missing_info) if missing_info else "chưa rõ ngữ cảnh",
    )

    # 3. Gọi LLM có cơ chế thử lại (2 lần, cách nhau 10s)
    try:
        llm_response = call_llm_with_retry(
            usr_prompt, sys_prompt, max_retries=2, delay_seconds=10.0
        )
    except Exception:
        error_msg = "Hệ thống đang gặp sự cố. Vui lòng thử lại sau giây lát."
        return {
            "clarification_question": None,
            "final_answer": error_msg,
            "is_clear": False,
        }

    # 4. Trích xuất và định dạng lần lượt từng câu hỏi làm rõ theo từng vấn đề
    clarifications = llm_response.get("clarifications")
    formatted_lines = [
        "Để giải đáp chính xác quy định Thuế Thu nhập Cá nhân, bạn vui lòng làm rõ các nội dung sau:"
    ]

    if isinstance(clarifications, list) and clarifications:
        for idx, item in enumerate(clarifications, 1):
            aspect = item.get("aspect", f"Nội dung {idx}")
            q_text = item.get("question", "") or f"Vui lòng cung cấp thêm thông tin về {aspect}."
            formatted_lines.append(f"\n### 📌 {idx}. Về {aspect}:")
            formatted_lines.append(q_text)

            raw_opts = item.get("options", [])
            opts = [str(o).strip() for o in raw_opts if str(o).strip()] if isinstance(raw_opts, list) else []
            if opts:
                formatted_lines.append("**Các phương án gợi ý (hoặc bạn có thể tự nhập):**")
                for o_idx, opt in enumerate(opts, 1):
                    formatted_lines.append(f"- **{idx}.{o_idx}**. {opt}")
                formatted_lines.append(f"- **{idx}.{len(opts) + 1}**. Khác (Bạn tự nhập nội dung cụ thể)")
    else:
        question = llm_response.get("question") or "Vui lòng cung cấp thêm thông tin chi tiết để hệ thống giải đáp chính xác."
        formatted_lines.append(f"\n{question}")
        raw_options = llm_response.get("options", [])
        if isinstance(raw_options, list) and raw_options:
            formatted_lines.append("\n**Vui lòng chọn một trong các phương án dưới đây hoặc nhập thông tin cụ thể:**")
            for idx, opt in enumerate(raw_options, 1):
                formatted_lines.append(f"{idx}. {opt}")
            formatted_lines.append(f"{len(raw_options) + 1}. Khác (Bạn tự nhập nội dung chi tiết)")

    formatted_clarification = "\n".join(formatted_lines)
    logger.info(f"--- NODE [clarify_information]: Đã tạo danh sách câu hỏi làm rõ thành công: \n{formatted_clarification} ---")

    return {
        "clarification_question": formatted_clarification,
        "final_answer": formatted_clarification,
        "is_clear": False,
    }
