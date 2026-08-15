"""
Package ingestion xử lý dữ liệu:
- parser: Parse clean text (.txt) sang dạng dữ liệu cấu trúc (JSON).
- chunker: Phân chia dữ liệu cấu trúc (JSON) thành các Chunks.
- relation_extractor: Trích xuất và xây dựng quan hệ pháp lý giữa các văn bản/điều khoản.
- embedder: Biến đổi các Chunks/Nodes thành Vector Embeddings.
- pipeline: Điều phối toàn bộ quy trình Ingestion Pipeline.
"""
