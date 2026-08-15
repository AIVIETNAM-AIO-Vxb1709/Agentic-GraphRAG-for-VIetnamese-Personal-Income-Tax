# -*- coding: utf-8 -*-

"""
Mô-đun styles: Định nghĩa CSS phong cách ChatGPT tối giản, sạch sẽ, hiện đại.
"""

CHATGPT_CUSTOM_CSS = """
<style>
/* Font chữ và định dạng chung */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* Header chính của ứng dụng */
.main-sticky-header {
    background-color: transparent !important;
    padding: 0 0 1rem 0 !important;
    border-bottom: 1px solid #e5e7eb !important;
    margin-bottom: 1.5rem !important;
}

@media (prefers-color-scheme: dark) {
    .main-sticky-header {
        border-bottom-color: #262626 !important;
    }
}

/* Đệm phần trên cùng của trang chính */
.main .block-container,
[data-testid="stMainBlockContainer"],
.block-container {
    padding-top: 2.5rem !important;
    padding-bottom: 3rem !important;
}

.main-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #10a37f;
    margin: 0;
    line-height: 1.3;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.main-subtitle {
    font-size: 0.92rem;
    color: #6e6e80;
    margin-top: 0.25rem;
    margin-bottom: 0;
}

/* Khung làm rõ phong cách Claude (Clarification Card) */
.clarify-card {
    background-color: #f7f7f8;
    border: 1.5px solid #d97706;
    border-radius: 10px;
    padding: 1.25rem;
    margin: 1rem 0;
    box-shadow: 0 2px 8px rgba(217, 119, 6, 0.08);
}

@media (prefers-color-scheme: dark) {
    .clarify-card {
        background-color: #262626;
        border-color: #f59e0b;
        box-shadow: 0 2px 8px rgba(245, 158, 11, 0.15);
    }
}

.clarify-title {
    font-weight: 600;
    color: #b45309;
    font-size: 1.05rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

@media (prefers-color-scheme: dark) {
    .clarify-title {
        color: #fbbf24;
    }
}

/* Khung suy nghĩ XAI của Agent */
.xai-badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    font-size: 0.8rem;
    font-weight: 600;
    border-radius: 4px;
    margin-right: 0.5rem;
    margin-bottom: 0.5rem;
}

.badge-in-scope {
    background-color: #d1fae5;
    color: #065f46;
}

.badge-out-scope {
    background-color: #fee2e2;
    color: #991b1b;
}

.badge-sufficient {
    background-color: #e0f2fe;
    color: #0369a1;
}

@media (prefers-color-scheme: dark) {
    .badge-in-scope {
        background-color: #064e3b;
        color: #a7f3d0;
    }
    .badge-out-scope {
        background-color: #7f1d1d;
        color: #fecaca;
    }
    .badge-sufficient {
        background-color: #0c4a6e;
        color: #bae6fd;
    }
}

/* Khung đọc văn bản toàn văn ở Tab 2 */
.document-viewer {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    padding: 1.25rem;
    font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
    font-size: 0.875rem;
    line-height: 1.6;
    max-height: 600px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
}

@media (prefers-color-scheme: dark) {
    .document-viewer {
        background-color: #1e1e1e;
        border-color: #374151;
        color: #d1d5db;
    }
}

/* Tag thông tin văn bản */
.doc-meta-card {
    background-color: #f9fafb;
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
}

/* Ẩn nút << thu gọn sidebar để fix cứng và cân bằng giao diện */
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"],
button[kind="header"] {
    display: none !important;
}

/* Định dạng sidebar cố định và căn đều với phần header */
[data-testid="stSidebar"] {
    min-width: 300px !important;
    max-width: 320px !important;
}

[data-testid="stSidebarUserContent"],
[data-testid="stSidebarContent"] {
    display: flex !important;
    flex-direction: column !important;
    justify-content: flex-start !important;
    padding-top: 7.8rem !important;
    padding-bottom: 2rem !important;
}

[data-testid="stSidebar"] hr {
    margin: 1rem 0;
}
</style>
"""
