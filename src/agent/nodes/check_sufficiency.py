# -*- coding: utf-8 -*-

"""
Mô-đun check_sufficiency: Nút 4 trong luồng Agentic PIT.

Chức năng:
- Đóng vai trò là Hội đồng Thẩm định & Giám định Căn cứ Pháp lý (Legal Evaluator / Critic).
- Nhận đầu vào:
  + `query` / `combined_query`: Câu hỏi trọng tâm.
  + `sub_queries`: Các chiều thông tin cần giải đáp từ Node 2.
  + `retrieved_docs`: Dữ liệu phân cấp Document { chunks } từ Node 3 (execute_tools).
  + `retrieval_count`: Bộ đếm lượt tra cứu (tối đa 2 lượt).
- Nhiệm vụ thẩm định:
  1. Đánh giá xem các nội dung Điều/Khoản trong các chunks đã ĐỦ để trả lời tất cả các sub-queries chưa.
  2. Nếu phát hiện NỘI DUNG MÂU THUẪN:
     - Kiểm tra đã có mối quan hệ pháp lý liên kết (AMENDED_BY, REPLACED_BY, GUIDED_BY, IMPLEMENTED_BY...) để giải quyết chưa?
     - Nếu chưa có quan hệ pháp lý: Kiểm tra xem trong text có câu dẫn chiếu (quy định tại...) hay không:
       * Nếu có dẫn chiếu trong text mà chưa có chunk đó ➔ Bóc tách 'retry_citations' hoặc sinh 'retry_queries' để lượt 2 kéo về.
       * Nếu không có mối quan hệ nào ➔ Nêu rõ vấn đề và sinh 'retry_queries'.
  3. Nếu thiếu thông tin ➔ Nêu rõ `missing_aspects` và sinh `retry_queries` trực tiếp.
- Ngắt vòng lặp an toàn khi `retrieval_count >= 2` (tự động coi là đủ để chuyển sang synthesize_answer).
"""

import json
import logging
import time
from typing import Any, Dict, List

from src.agent.state import AgentState
from src.generation.llm import GroqLLMClient
from src.generation.prompt import (
    CHECK_SUFFICIENCY_SYSTEM_PROMPT,
    CHECK_SUFFICIENCY_USER_PROMPT,
)

logger = logging.getLogger(__name__)

llm_client = GroqLLMClient()


def call_llm_with_retry(
    usr_prompt: str, sys_prompt: str, max_retries: int = 2, delay_seconds: float = 10.0
) -> Dict[str, Any]:
    """
    Gọi LLM Client với cơ chế thử lại nếu gặp lỗi kết nối (2 lần x 10s).
    Nếu vẫn không thể kết nối, tự động trả về dictionary rỗng để kích hoạt Fallback êm dịu.
    """
    for attempt in range(max_retries + 1):
        try:
            return llm_client.generate_json(usr_prompt, system_prompt=sys_prompt)
        except Exception as e:
            if attempt < max_retries:
                logger.warning(
                    f"⚠️ Tạm gián đoạn kết nối LLM tại check_sufficiency (lần thử {attempt + 1}/{max_retries + 1}): {e}. "
                    f"Thử lại sau {delay_seconds} giây..."
                )
                time.sleep(delay_seconds)
            else:
                logger.warning(
                    f"⚠️ Không thể kết nối LLM sau {max_retries + 1} lần thử: {e}. "
                    f"Kích hoạt cơ chế bỏ qua thẩm định an toàn."
                )
                return {}


def format_hierarchical_context_for_prompt(docs: List[Dict[str, Any]]) -> str:
    """
    Chuyển đổi danh sách Document { chunks } thành văn bản có cấu trúc rõ ràng cho LLM thẩm định.

    Args:
        docs: Danh sách các đối tượng Document phân cấp.

    Returns:
        Chuỗi văn bản định dạng rõ ràng các cấp văn bản, điều khoản và dẫn chiếu kèm relation_type.
    """
    if not docs:
        return "Không có văn bản nào được tìm thấy."

    lines = []
    for d_idx, doc in enumerate(docs, 1):
        doc_title = doc.get("title") or doc.get("doc_id", "Văn bản")
        doc_id = doc.get("doc_id", "")
        lines.append(f"=== VĂN BẢN [{d_idx}]: {doc_title} (Mã: {doc_id}) ===")

        chunks = doc.get("chunks", [])
        for c_idx, ch in enumerate(chunks, 1):
            cid = ch.get("chunk_id", "")
            text = ch.get("text", "").strip()
            rel = ch.get("relation_type")
            rel_str = f" | Quan hệ pháp lý: {rel}" if rel else ""
            lines.append(f"  [Điều/Khoản {d_idx}.{c_idx}] (Mã chunk: {cid}{rel_str}):\n{text}")

            # Nếu có các văn bản dẫn chiếu mở rộng
            exp_refs = ch.get("expanded_references", [])
            if exp_refs:
                lines.append(f"    ↳ CÁC VĂN BẢN/ĐIỀU KHOẢN ĐƯỢC DẪN CHIẾU LIÊN KẾT:")
                for exp_d in exp_refs:
                    exp_title = exp_d.get("title") or exp_d.get("doc_id")
                    for exp_c in exp_d.get("chunks", []):
                        exp_c_text = exp_c.get("text", "").strip()
                        c_rel = exp_c.get("relation_type") or exp_d.get("relation_type") or "DẪN CHIẾU"
                        lines.append(
                            f"      * [Quan hệ pháp lý: {c_rel}] Văn bản: {exp_title} (Mã chunk: {exp_c.get('chunk_id')}):\n{exp_c_text}"
                        )

        lines.append("")  # Dòng trống ngăn cách giữa các văn bản
    return "\n".join(lines)


def check_sufficiency_node(state: AgentState) -> Dict[str, Any]:
    """
    Nút 4: Thẩm định độ đủ dữ liệu & kiểm tra mối quan hệ giải quyết mâu thuẫn.

    Args:
        state: Trạng thái hiện tại của Agent.

    Returns:
        Dictionary cập nhật:
        - is_sufficient: bool
        - missing_aspects: List[str]
        - sub_queries: List[str] (được cập nhật nếu có retry_queries)
        - citations: List[Dict] (được cập nhật nếu có retry_citations)
        - contradiction_notes: str
    """
    query = state.get("combined_query") or state.get("original_query", "")
    sub_queries = state.get("sub_queries", [])
    retrieved_docs = state.get("retrieved_docs", [])
    retrieval_count = state.get("retrieval_count", 1)

    logger.info(
        f"--- NODE 4 [check_sufficiency]: Bắt đầu thẩm định tính đầy đủ & mâu thuẫn (Lượt {retrieval_count}/2) ---"
    )

    # 1. Nếu đã qua 2 lượt tra cứu hoặc không có tài liệu nào, ngắt vòng lặp an toàn
    if retrieval_count >= 2:
        logger.info("✓ Đã đạt giới hạn tối đa 2 lượt tra cứu ➔ Tự động chuyển sang tổng hợp câu trả lời.")
        return {
            "is_sufficient": True,
            "missing_aspects": state.get("missing_aspects", []),
            "contradiction_notes": state.get("contradiction_notes", ""),
        }

    # 2. Định dạng ngữ cảnh và câu hỏi con cho LLM
    context_text = format_hierarchical_context_for_prompt(retrieved_docs)
    sub_queries_text = (
        "\n".join([f"- {sq}" for sq in sub_queries])
        if sub_queries
        else f"- {query}"
    )

    user_prompt = CHECK_SUFFICIENCY_USER_PROMPT.format(
        query=query,
        sub_queries=sub_queries_text,
        context=context_text,
    )

    try:
        parsed = call_llm_with_retry(
            usr_prompt=user_prompt,
            sys_prompt=CHECK_SUFFICIENCY_SYSTEM_PROMPT,
            max_retries=2,
            delay_seconds=10.0,
        )

        if not parsed:
            logger.warning("⚠️ Không thể thẩm định qua LLM ➔ Tự động bỏ qua an toàn và chuyển sang tổng hợp câu trả lời.")
            return {
                "is_sufficient": True,
                "missing_aspects": [],
                "contradiction_notes": "",
            }

        is_sufficient: bool = bool(parsed.get("is_sufficient", True))
        missing_aspects: List[str] = parsed.get("missing_aspects", [])
        retry_queries: List[str] = parsed.get("retry_queries", [])
        retry_citations: List[Dict[str, Any]] = [
            c for c in parsed.get("retry_citations", []) if isinstance(c, dict) and c.get("doc_identifier")
        ]
        contradiction_notes: str = parsed.get("contradiction_notes", "")

        logger.info(
            f"✓ Kết quả thẩm định: is_sufficient={is_sufficient} | "
            f"Thiếu: {len(missing_aspects)} khía cạnh | "
            f"Retry queries: {len(retry_queries)} câu | "
            f"Retry citations: {len(retry_citations)} trích dẫn"
        )

        if not is_sufficient:
            logger.info(f"  ⚠️ Lý do chưa đủ: {missing_aspects}")
            if retry_queries:
                logger.info(f"  🔄 Sub-queries mới cho Lượt 2: {retry_queries}")
            if retry_citations:
                logger.info(f"  🔄 Citations mới cho Lượt 2: {retry_citations}")

        output_state: Dict[str, Any] = {
            "is_sufficient": is_sufficient,
            "missing_aspects": missing_aspects,
            "contradiction_notes": contradiction_notes,
        }

        # Nếu chưa đủ thông tin, cập nhật sub_queries và citations để lượt 2 tra cứu bổ sung
        if not is_sufficient:
            if retry_queries:
                output_state["sub_queries"] = retry_queries
            if retry_citations:
                output_state["citations"] = retry_citations

        return output_state

    except Exception as e:
        logger.warning(f"⚠️ Ngoại lệ tại check_sufficiency_node: {e} ➔ Tự động bỏ qua an toàn.")
        return {
            "is_sufficient": True,
            "missing_aspects": [],
            "contradiction_notes": "",
        }
