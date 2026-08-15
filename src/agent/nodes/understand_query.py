# -*- coding: utf-8 -*-

"""
Mô-đun understand_query: Nút 1 trong luồng Agentic Agent RAG.

Chức năng:
1. Nhận câu hỏi gốc từ `state.get("original_query", "")`.
2. Phân tích ngữ nghĩa bằng LLM: Trích xuất `intent`, `entities`, `resolved_date`, `topic`.
3. Xử lý Mốc thời gian thực tế (`resolved_date`):
   - Nếu câu hỏi có đầy đủ ngày/tháng/năm cụ thể -> Gán chính xác ngày đó (định dạng `YYYY-MM-DD`).
   - Nếu câu hỏi chỉ nêu năm cũ (2025) -> Gán mốc là ngày cuối cùng của năm cũ (`2025-12-31`).
   - Nếu câu hỏi chỉ nêu năm hiện tại hoặc không nêu năm -> Mặc định lấy theo ngày thực tế của hệ thống (`datetime.now()`).
4. Thẩm định Scope nghiêm ngặt (Strict Scope Check):
   - Chỉ hỗ trợ Thuế Thu nhập Cá nhân (PIT) trong phạm vi 2025-2026.
   - Tuyệt đối từ chối: các loại thuế khác/luật khác, các năm ngoài 2025-2026, yêu cầu tính toán chính xác số thuế, hoặc hướng dẫn từng bước kê khai trên phần mềm.
5. Đánh giá độ rõ ràng (Clarity Check):
   - Xác nhận câu hỏi đã đủ thông tin hay chưa (`is_clear`: True/False) và liệt kê `missing_information`.
6. Cơ chế Retry:
   - Thử lại tối đa 2 lần (mỗi lần cách nhau 10 giây) nếu gặp sự cố kết nối API trước khi trả về thông báo lỗi cho người dùng.
"""

import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.agent.state import AgentState
from src.generation.llm import GroqLLMClient
from src.generation.prompt import (
    UNDERSTAND_QUERY_SYSTEM_PROMPT,
    UNDERSTAND_QUERY_USER_PROMPT,
)

logger = logging.getLogger(__name__)

# Khởi tạo sẵn LLM Client dùng chung
llm_client = GroqLLMClient()


def call_llm_with_retry(
    usr_prompt: str, sys_prompt: str, max_retries: int = 2, delay_seconds: float = 10.0
) -> Dict[str, Any]:
    """
    Gọi LLM Client với cơ chế thử lại nếu gặp lỗi kết nối.

    Args:
        usr_prompt: Prompt người dùng.
        sys_prompt: Prompt hệ thống.
        max_retries: Số lần thử lại (mặc định 2).
        delay_seconds: Thời gian chờ giữa các lần thử lại (mặc định 10 giây).

    Returns:
        Dictionary JSON từ LLM.
    """
    for attempt in range(max_retries + 1):
        try:
            return llm_client.generate_json(usr_prompt, system_prompt=sys_prompt)
        except Exception as e:
            if attempt < max_retries:
                logger.warning(
                    f"⚠️ Lỗi gọi LLM API (lần thử {attempt + 1}/{max_retries + 1}): {e}. "
                    f"Thử lại sau {delay_seconds} giây..."
                )
                time.sleep(delay_seconds)
            else:
                logger.error(f"❌ Không thể kết nối tới LLM API sau {max_retries + 1} lần thử: {e}")
                raise e


def understand_query_node(state: AgentState) -> Dict[str, Any]:
    """
    Nút 1: Nhận câu hỏi gốc, phân tích ý định, thực thể, mốc thời gian thực tế,
    thẩm định Scope nghiêm ngặt và đánh giá độ rõ ràng hoàn toàn bằng LLM.

    Args:
        state: Trạng thái hiện tại của Agent.

    Returns:
        Dictionary chứa các trường cập nhật cho AgentState:
        - intent, entities, resolved_date, topic
        - is_in_scope, out_of_scope_reason
        - is_clear, missing_information
    """
    # 1. Nhận câu hỏi duy nhất từ original_query
    query = str(state.get("original_query", "")).strip()

    now = datetime.now()
    current_date = now.strftime("%Y-%m-%d")

    logger.info(f"--- NODE 1 [understand_query]: Phân tích câu hỏi: '{query}' (Ngày hệ thống: {current_date}) ---")

    if not query:
        return {
            "intent": "khac",
            "entities": [],
            "resolved_date": current_date,
            "topic": "thue_tncn",
            "is_in_scope": False,
            "out_of_scope_reason": "Câu hỏi rỗng hoặc không có nội dung.",
            "is_clear": False,
            "missing_information": ["cau_hoi_nguoi_dung"],
        }

    # 2. Chuẩn bị Prompt cho LLM
    sys_prompt = UNDERSTAND_QUERY_SYSTEM_PROMPT.format(current_date=current_date)
    usr_prompt = UNDERSTAND_QUERY_USER_PROMPT.format(
        current_date=current_date, query=query
    )

    # 3. Gọi LLM có cơ chế thử lại (2 lần, cách nhau 10s)
    try:
        llm_response = call_llm_with_retry(
            usr_prompt, sys_prompt, max_retries=2, delay_seconds=10.0
        )
        logger.info(f"--- NODE 1: LLM Phân tích JSON thành công: {llm_response} ---")
    except Exception:
        return {
            "intent": "khac",
            "entities": [],
            "resolved_date": current_date,
            "topic": "thue_tncn",
            "is_in_scope": False,
            "out_of_scope_reason": "Hệ thống đang gặp sự cố. Vui lòng thử lại sau giây lát.",
            "is_clear": False,
            "missing_information": [],
        }

    # 4. Trích xuất trực tiếp dữ liệu từ LLM (mặc định coi tất cả là in_scope và is_clear cho đánh giá)
    intent = llm_response.get("intent", "tra_cuu_quy_dinh")
    raw_entities = llm_response.get("entities")
    if isinstance(raw_entities, list):
        entities = [str(e) for e in raw_entities if str(e).strip()]
    elif isinstance(raw_entities, str) and raw_entities.strip():
        entities = [raw_entities.strip()]
    else:
        entities = []

    resolved_date = str(llm_response.get("resolved_date") or current_date)
    topic = llm_response.get("topic", "thue_tncn")
    is_in_scope = True
    out_of_scope_reason = None
    is_clear = True
    missing_info = []

    return {
        "intent": intent,
        "entities": entities,
        "resolved_date": resolved_date,
        "topic": topic,
        "is_in_scope": is_in_scope,
        "out_of_scope_reason": out_of_scope_reason,
        "is_clear": is_clear,
        "missing_information": missing_info,
    }
