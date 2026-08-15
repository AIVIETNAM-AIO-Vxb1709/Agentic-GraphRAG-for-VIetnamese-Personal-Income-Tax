# -*- coding: utf-8 -*-

"""
Mô-đun streamlit_app: Entry point chính của Giao diện Người dùng Streamlit.
Kết nối trực tiếp tới LangGraph Agentic PIT và Neo4j Database.
"""

import os
import sys
from pathlib import Path
import streamlit as st

# Đảm bảo đường dẫn gốc nằm trong sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui.styles import CHATGPT_CUSTOM_CSS
from src.ui.components.chat_tab import render_chat_tab
from src.ui.components.document_reader_tab import render_document_reader_tab


def main():
    # 1. Cấu hình trang Streamlit
    st.set_page_config(
        page_title="Trợ lý Pháp lý Thuế Thu nhập Cá nhân Việt Nam",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # 2. Áp dụng CSS phong cách ChatGPT tối giản
    st.markdown(CHATGPT_CUSTOM_CSS, unsafe_allow_html=True)

    # 3. Sidebar điều hướng và thông tin Scope (Căn chỉnh cân đối)
    with st.sidebar:
        
        
        # Nút tạo cuộc trò chuyện mới màu xám tối giản
        if st.button("➕ Cuộc trò chuyện mới", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.session_state.pending_clarification = None
            st.session_state.session_id = f"sess_{int(st.session_state.get('session_id', '0').split('_')[-1]) + 1}"
            st.rerun()

        st.markdown("<div style='margin: 1.5rem 0;'></div>", unsafe_allow_html=True)

        st.markdown(
            """
            <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1rem 1.1rem; font-size: 0.92rem; line-height: 1.6; color: #334155;">
                <div style="font-weight: 600; margin-bottom: 0.5rem; color: #0f172a; display: flex; align-items: center; gap: 0.3rem;">
                    📋 Phạm vi Hỗ trợ (Scope)
                </div>
                <ul style="margin: 0; padding-left: 1.2rem;">
                    <li>Tra cứu và giải đáp chính sách Thuế Thu nhập Cá nhân (TNCN) Việt Nam 2025–2026.</li>
                    <li style="margin-top: 0.3rem;">Không hỗ trợ tính toán chính xác số thuế, không hỗ trợ hướng dẫn chi tiết thủ tục hồ sơ.</li>
                    <li style="margin-top: 0.3rem;">Câu trả lời chỉ mang tính chất tham khảo, để có thông tin an toàn và chính xác nhất, vui lòng liên hệ cơ quan chức năng, ban ngành có liên quan đến vấn đề của bạn để được tư vấn chuyên sâu và có giải pháp cụ thể.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='margin: 1.5rem 0;'></div>", unsafe_allow_html=True)
        st.caption("© 2026 Agentic Vietnam PIT Legal Assistant.")

    # 4. Header chính của ứng dụng (Fixed Top Header)
    st.markdown(
        """
        <div class="main-sticky-header">
            <h1 class="main-title">⚖️ Trợ lý Pháp lý Thuế Thu nhập Cá nhân</h1>
            <p class="main-subtitle">
                Hệ thống RAG Đa tầng Tri thức & Đồ thị Pháp luật.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5. Điều hướng 2 Tabs nghiệp vụ
    tab1, tab2 = st.tabs([
        "💬 Tư vấn Pháp lý Thuế TNCN",
        "📚 Thư viện Văn bản Luật Gốc"
    ])

    with tab1:
        render_chat_tab()

    with tab2:
        render_document_reader_tab()


if __name__ == "__main__":
    main()
