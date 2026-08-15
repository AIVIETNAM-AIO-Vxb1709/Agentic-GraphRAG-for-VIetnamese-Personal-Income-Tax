# -*- coding: utf-8 -*-

"""
Mô-đun document_reader_tab: Giao diện và logic Tab 2 (Thư viện Văn bản Luật Gốc).
Đọc danh mục từ data/catalog/documents.json và đọc toàn văn các file .txt tương ứng.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List
import streamlit as st

CATALOG_PATH = Path("data/catalog/documents.json")


def load_documents_catalog() -> List[Dict[str, Any]]:
    """Đọc danh mục toàn bộ văn bản từ file data/catalog/documents.json."""
    if not CATALOG_PATH.exists():
        return []
    try:
        with open(CATALOG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                return data.get("documents", [])
            return []
    except Exception as e:
        st.error(f"Lỗi khi đọc danh mục văn bản: {e}")
        return []


def get_doc_id_to_official_map(docs: List[Dict[str, Any]]) -> Dict[str, str]:
    """Tạo bản đồ tra cứu từ doc_id sang official_number."""
    mapping = {}
    for d in docs:
        did = d.get("doc_id")
        num = d.get("official_number")
        if did and num:
            mapping[did] = num
    return mapping


def format_doc_references(doc_ids: List[str], mapping: Dict[str, str]) -> List[str]:
    """Chuyển đổi danh sách doc_id sang official_number."""
    result = []
    for did in doc_ids:
        if did in mapping:
            result.append(mapping[did])
        else:
            # Fallback: tách từ chuỗi doc_id nếu chưa có trong catalog
            parts = did.split("_")
            if len(parts) >= 4:
                result.append(f"{parts[1]}/{parts[2]}/{parts[3]}")
            else:
                result.append(did)
    return result


def render_document_reader_tab():
    """Render toàn bộ giao diện Tab 2: Thư viện & Tra cứu Văn bản Luật Gốc."""
    st.markdown("### 📚 Thư viện & Tra cứu Văn bản Quy phạm Pháp luật Gốc")
    st.caption("Tra cứu danh mục và đọc toàn văn các văn bản pháp luật Thuế TNCN & Quản lý thuế mới nhất.")

    docs = load_documents_catalog()
    if not docs:
        st.warning("⚠️ Không tìm thấy dữ liệu danh mục văn bản tại `data/catalog/documents.json`.")
        return

    id_to_num_map = get_doc_id_to_official_map(docs)

    # 1. Bộ chọn văn bản
    doc_options = {}
    for d in docs:
        doc_id = d.get("doc_id", "")
        title = d.get("title", doc_id)
        number = d.get("official_number", "")
        label = f"[{d.get('doc_type', 'Văn bản')}] {title}"
        doc_options[label] = d

    selected_label = st.selectbox(
        "📄 Chọn văn bản quy phạm pháp luật cần tra cứu:",
        list(doc_options.keys()),
        index=0
    )

    selected_doc = doc_options[selected_label]

    # 2. Thẻ hiển thị Siêu dữ liệu Pháp lý của Văn bản (Typography tự nhiên, không bôi đậm quá mức)
    replaced_by_id = selected_doc.get("replaced_by")
    amended_by_ids = selected_doc.get("amended_by", [])
    guided_ids = selected_doc.get("guided_by", [])
    implemented_ids = selected_doc.get("implemented_by", [])

    rel_info_html = ""
    rel_items = []
    if replaced_by_id:
        rep_num = id_to_num_map.get(replaced_by_id, replaced_by_id)
        rel_items.append(f"<span style='color: #4b5563;'>Thay thế bởi:</span> <span style='color: #1d4ed8;'>{rep_num}</span>")
    if amended_by_ids:
        amended_nums = format_doc_references(amended_by_ids, id_to_num_map)
        rel_items.append(f"<span style='color: #4b5563;'>Sửa đổi, bổ sung bởi:</span> <span style='color: #1d4ed8;'>{',  '.join(amended_nums)}</span>")
    if guided_ids:
        guided_nums = format_doc_references(guided_ids, id_to_num_map)
        rel_items.append(f"<span style='color: #4b5563;'>Hướng dẫn bởi:</span> <span style='color: #1d4ed8;'>{',  '.join(guided_nums)}</span>")
    if implemented_ids:
        impl_nums = format_doc_references(implemented_ids, id_to_num_map)
        rel_items.append(f"<span style='color: #4b5563;'>Quy định chi tiết bởi:</span> <span style='color: #1d4ed8;'>{',  '.join(impl_nums)}</span>")

    if rel_items:
        rel_info_html = f"""
        <div style="margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid #e5e7eb; font-size: 1rem; line-height: 1.6;">
            {' &nbsp;&nbsp;|&nbsp;&nbsp; '.join(rel_items)}
        </div>
        """

    exp_date = selected_doc.get("expiration_date")
    exp_str = exp_date if exp_date else "Chưa có thông tin"

    st.markdown(
        f"""
        <div style="
            background-color: #f9fafb;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1.1rem 1.4rem;
            margin: 0.8rem 0 1.2rem 0;
            font-size: 1rem;
            line-height: 1.7;
            color: #1f2937;
        ">
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem 2rem;">
                <div><span style="color: #4b5563;">Số hiệu:</span> {selected_doc.get('official_number', 'N/A')}</div>
                <div><span style="color: #4b5563;">Ngày có hiệu lực:</span> {selected_doc.get('effective_date', 'N/A')}</div>
                <div><span style="color: #4b5563;">Loại văn bản:</span> {selected_doc.get('doc_type', 'N/A')}</div>
                <div><span style="color: #4b5563;">Ngày hết hiệu lực:</span> {exp_str}</div>
            </div>
            {rel_info_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. Đọc toàn văn tệp .txt
    file_paths = selected_doc.get("file_paths", {})
    text_rel_path = file_paths.get("text", "")

    if not text_rel_path:
        st.warning(f"Không có đường dẫn tệp văn bản text cho văn bản `{selected_doc.get('doc_id')}`.")
        return

    full_text_path = Path(text_rel_path)
    if not full_text_path.exists():
        st.error(f"❌ Không tìm thấy tệp văn bản tại đường dẫn: `{full_text_path}`")
        return

    try:
        with open(full_text_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        st.error(f"Lỗi khi đọc tệp văn bản: {e}")
        return

    # 4. Khung hiển thị toàn văn văn bản rõ ràng, cho phép bôi đen copy/paste mượt mà
    st.markdown(f"#### 📖 Toàn văn nội dung: {selected_doc.get('title')}")
    st.markdown(
        f"""
        <div style="
            background-color: var(--background-color, #ffffff);
            color: var(--text-color, #111827);
            border: 1px solid #d1d5db;
            border-radius: 8px;
            padding: 1.25rem;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            font-size: 0.95rem;
            line-height: 1.7;
            height: 600px;
            overflow-y: auto;
            white-space: pre-wrap;
            user-select: text;
            -webkit-user-select: text;
        ">{content}</div>
        """,
        unsafe_allow_html=True,
    )
