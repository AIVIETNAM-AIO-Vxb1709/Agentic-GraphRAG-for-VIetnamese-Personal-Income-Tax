# -*- coding: utf-8 -*-

"""
Mô-đun chat_tab: Giao diện và logic Tab 1 (Tư vấn Pháp lý Thuế TNCN).
Hỗ trợ hội thoại đa lượt, khung làm rõ kiểu Claude và XAI suy nghĩ tinh gọn của Agent.
"""

import time
from typing import Any, Dict, List
import streamlit as st

from src.agent.graph import app as agent_app


import re

def parse_chunk_id_to_label(cid: str) -> str:
    """Chuyển mã chunk_id dạng 'ND_253_2026_ND-CP_A48_C2' thành 'Điều 48 Khoản 2'."""
    if not cid:
        return ""
    
    parts = []
    # Tìm Điều: _A<số>
    art_match = re.search(r"_A(\d+)", cid)
    if art_match:
        parts.append(f"Điều {art_match.group(1)}")
    
    # Tìm Khoản: _C<số>
    clause_match = re.search(r"_C(\d+)", cid)
    if clause_match:
        parts.append(f"Khoản {clause_match.group(1)}")
        
    # Tìm Điểm: _P<ký tự>
    point_match = re.search(r"_P([a-zA-Z0-9]+)", cid)
    if point_match:
        parts.append(f"Điểm {point_match.group(1)}")
        
    if parts:
        return " ".join(parts)
    return cid


def extract_concise_citations(retrieved_docs: List[Dict[str, Any]]) -> List[str]:
    """
    Trích xuất danh sách ngắn gọn các Văn bản / Điều / Khoản / Điểm từ retrieved_docs.
    Ví dụ: 'Nghị định số 253/2026/NĐ-CP — Điều 48 Khoản 2'
    """
    citations: List[str] = []
    seen = set()

    for doc in retrieved_docs:
        doc_title = doc.get("title") or doc.get("doc_id", "Văn bản")
        for chunk in doc.get("chunks", []):
            cid = chunk.get("chunk_id", "")
            art = chunk.get("article_title") or chunk.get("article_number") or ""
            clause = chunk.get("clause_number") or ""
            point = chunk.get("point_id") or ""

            # Tạo chuỗi tóm tắt Điều/Khoản
            detail_parts = []
            if art:
                detail_parts.append(f"Điều {art}" if not str(art).startswith("Điều") else str(art))
            if clause:
                detail_parts.append(f"Khoản {clause}" if not str(clause).startswith("Khoản") else str(clause))
            if point:
                detail_parts.append(f"Điểm {point}" if not str(point).startswith("Điểm") else str(point))

            detail_str = " ".join(detail_parts) if detail_parts else parse_chunk_id_to_label(cid)
            cite_str = f"**{doc_title}** — {detail_str}" if detail_str else f"**{doc_title}**"

            if cite_str not in seen:
                seen.add(cite_str)
                citations.append(cite_str)

            # Các văn bản dẫn chiếu 1-hop
            for exp_doc in chunk.get("expanded_references", []):
                exp_title = exp_doc.get("title") or exp_doc.get("doc_id", "Văn bản dẫn chiếu")
                for exp_chunk in exp_doc.get("chunks", []):
                    exp_cid = exp_chunk.get("chunk_id", "")
                    exp_art = exp_chunk.get("article_title") or exp_chunk.get("article_number") or ""
                    exp_clause = exp_chunk.get("clause_number") or ""
                    
                    exp_parts = []
                    if exp_art:
                        exp_parts.append(f"Điều {exp_art}" if not str(exp_art).startswith("Điều") else str(exp_art))
                    if exp_clause:
                        exp_parts.append(f"Khoản {exp_clause}" if not str(exp_clause).startswith("Khoản") else str(exp_clause))
                    
                    exp_detail = " ".join(exp_parts) if exp_parts else parse_chunk_id_to_label(exp_cid)
                    exp_str = f"**{exp_title}** — {exp_detail}" if exp_detail else f"**{exp_title}**"

                    if exp_str not in seen:
                        seen.add(exp_str)
                        citations.append(exp_str)

    return citations


def render_chat_tab():
    """Render toàn bộ giao diện và logic của Tab 1: Tư vấn Pháp lý Thuế TNCN."""

    # 1. Khởi tạo session_state cho hội thoại
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào! Bạn đang cần trợ giúp gì?"
                ),
                "xai_info": None,
            }
        ]

    if "pending_clarification" not in st.session_state:
        st.session_state.pending_clarification = None

    if "session_id" not in st.session_state:
        st.session_state.session_id = f"sess_{int(time.time())}"

    # 2. Hiển thị lịch sử tin nhắn
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Render phần XAI suy nghĩ của Agent nếu có
            xai = msg.get("xai_info")
            if xai:
                with st.expander("🧠 Quá trình Suy luận của Agent", expanded=False):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        scope_status = "✅ Trong phạm vi" if xai.get("is_in_scope") else "❌ Ngoài phạm vi"
                        st.markdown(f"**Phạm vi:** {scope_status}")
                    with col2:
                        clear_status = "✅ Đầy đủ dữ kiện" if xai.get("is_clear", True) else "⚠️ Cần làm rõ"
                        st.markdown(f"**Dữ liệu đầu vào:** {clear_status}")
                    with col3:
                        suff_status = "✅ Đầy đủ để kết luận" if xai.get("is_sufficient") else "⚠️ Cần đối soát thêm"
                        st.markdown(f"**Căn cứ pháp lý:** {suff_status}")

                    sub_queries = xai.get("sub_queries", [])
                    if sub_queries:
                        st.markdown("**Chiều thông tin bóc tách:**")
                        for idx, sq in enumerate(sub_queries, 1):
                            st.markdown(f"- {idx}. *{sq}*")

                    citations = xai.get("citations", [])
                    if citations:
                        st.markdown("**Tập hợp căn cứ pháp lý:**")
                        for cit in citations:
                            st.markdown(f"- {cit}")

                    latency = xai.get("latency_seconds")
                    if latency is not None:
                        st.markdown(f"⏱️ **Thời gian phản hồi:** `{latency:.2f} giây`")

    # 3. Khung làm rõ kiểu Claude (nếu Agent yêu cầu làm rõ)
    if st.session_state.pending_clarification:
        clarify_data = st.session_state.pending_clarification
        q_text = clarify_data.get("clarifying_question", "Vui lòng cung cấp thêm thông tin để làm rõ:")
        options = clarify_data.get("options", [])
        orig_query = clarify_data.get("original_query", "")

        st.markdown(
            f"""
            <div class="clarify-card">
                <div class="clarify-title">❓ Yêu cầu làm rõ thông tin từ Trợ lý</div>
                <p><strong>{q_text}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form(key="clarification_form"):
            selected_option = None
            if options:
                radio_choices = options + ["Tùy chọn khác (tự nhập bên dưới)"]
                selected_option = st.radio("Chọn phương án phù hợp:", radio_choices, index=0)

            custom_text = st.text_input("Nhập thông tin làm rõ chi tiết (nếu có):", placeholder="Ví dụ: Đây là căn nhà duy nhất tôi đứng tên sở hữu...")

            submitted = st.form_submit_button("🚀 Gửi thông tin làm rõ", use_container_width=True)

            if submitted:
                # Tổng hợp thông tin làm rõ
                chosen_answer = custom_text.strip() if custom_text.strip() else (selected_option if selected_option != "Tùy chọn khác (tự nhập bên dưới)" else "")
                if not chosen_answer and options:
                    chosen_answer = options[0]

                clarified_full_query = f"{orig_query} (Làm rõ: {chosen_answer})"

                # Thêm tin nhắn người dùng
                st.session_state.messages.append(
                    {"role": "user", "content": f"*{chosen_answer}*"}
                )

                # Reset trạng thái làm rõ
                st.session_state.pending_clarification = None

                # Chạy Agent với câu hỏi đã làm rõ
                execute_agent_query(clarified_full_query)
                st.rerun()

    # 4. Ô nhập câu hỏi chính
    user_input = st.chat_input("Nhập câu hỏi pháp lý về Thuế TNCN (áp dụng từ 01/7/2026)...")

    if user_input and not st.session_state.pending_clarification:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        execute_agent_query(user_input)


def stream_text_words(text: str, delay: float = 0.015):
    """Generator sinh từng từ kèm khoảng cách để tạo hiệu ứng gõ chữ như ChatGPT."""
    words = text.split(" ")
    for idx, word in enumerate(words):
        yield word + (" " if idx < len(words) - 1 else "")
        time.sleep(delay)


def execute_agent_query(query: str):
    """Gọi LangGraph Agent thực thi câu hỏi và sinh chữ streaming vào giao diện."""
    initial_state = {
        "original_query": query,
        "combined_query": query,
        "clarification_response": None,
        "intent": None,
        "entities": [],
        "resolved_date": "2026-07-01",
        "topic": None,
        "is_in_scope": True,
        "out_of_scope_reason": None,
        "is_clear": True,
        "missing_information": [],
        "clarification_question": None,
        "sub_queries": [],
        "citations": [],
        "retrieved_docs": [],
        "retrieval_count": 0,
        "is_sufficient": True,
        "missing_aspects": [],
        "contradiction_notes": None,
        "contradictions": [],
        "final_answer": "",
    }

    start_time = time.time()

    with st.spinner("Đang tra cứu đồ thị luật và tổng hợp căn cứ pháp lý..."):
        try:
            final_state = agent_app.invoke(initial_state)
            latency = time.time() - start_time
        except Exception as e:
            latency = time.time() - start_time
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"❌ Đã xảy ra lỗi trong quá trình xử lý: {e}",
                "xai_info": None
            })
            return

    # Kiểm tra trường hợp cần làm rõ thông tin
    is_clear = final_state.get("is_clear", True)
    clarify_q = final_state.get("clarification_question")
    missing_info = final_state.get("missing_information", [])

    if not is_clear and clarify_q:
        st.session_state.pending_clarification = {
            "original_query": query,
            "clarifying_question": clarify_q,
            "options": missing_info if missing_info else [],
            "session_id": st.session_state.session_id,
        }
        st.rerun()
        return

    # Trả về câu trả lời hoàn tất
    answer = final_state.get("final_answer", "")
    retrieved_docs = final_state.get("retrieved_docs", [])
    citations_list = extract_concise_citations(retrieved_docs)

    xai_info = {
        "is_in_scope": final_state.get("is_in_scope", True),
        "is_clear": final_state.get("is_clear", True),
        "is_sufficient": final_state.get("is_sufficient", True),
        "sub_queries": final_state.get("sub_queries", []),
        "citations": citations_list,
        "latency_seconds": latency,
    }

    # Hiển thị câu trả lời với hiệu ứng sinh chữ streaming song song
    with st.chat_message("assistant"):
        st.write_stream(stream_text_words(answer))

        with st.expander("🧠 Quá trình Suy luận của Agent", expanded=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                scope_status = "✅ Trong phạm vi" if xai_info.get("is_in_scope") else "❌ Ngoài phạm vi"
                st.markdown(f"**Phạm vi:** {scope_status}")
            with col2:
                clear_status = "✅ Đầy đủ dữ kiện" if xai_info.get("is_clear", True) else "⚠️ Cần làm rõ"
                st.markdown(f"**Dữ liệu đầu vào:** {clear_status}")
            with col3:
                suff_status = "✅ Đầy đủ dữ kiện" if xai_info.get("is_sufficient") else "⚠️ Cần đối soát thêm"
                st.markdown(f"**Căn cứ pháp lý:** {suff_status}")

            sub_queries = xai_info.get("sub_queries", [])
            if sub_queries:
                st.markdown("**Chiều thông tin bóc tách:**")
                for idx, sq in enumerate(sub_queries, 1):
                    st.markdown(f"- {idx}. *{sq}*")

            citations = xai_info.get("citations", [])
            if citations:
                st.markdown("**Tập hợp căn cứ pháp lý:**")
                for cit in citations:
                    st.markdown(f"- {cit}")

            if latency is not None:
                st.markdown(f"⏱️ **Thời gian phản hồi:** `{latency:.2f} giây`")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "xai_info": xai_info,
    })
