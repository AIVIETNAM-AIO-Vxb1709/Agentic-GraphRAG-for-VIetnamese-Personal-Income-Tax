"""
Module pipeline: Điều phối toàn bộ quy trình Ingestion Pipeline (Master Orchestrator).

Quy trình xử lý End-to-End:
 1. Parse (.txt sạch -> .json cấu trúc): src/ingestion/parser.py
 2. Chunk (Phân đoạn văn bản theo Điều/Khoản/Điểm): src/ingestion/chunker.py
 3. Extract Relations (Bóc tách trích dẫn & mối quan hệ pháp lý): src/ingestion/relation_extractor.py
 4. Embed (Tạo Vector Embeddings cho RAG Search): src/ingestion/embedder.py
"""

import os
import sys
import argparse
from typing import Dict, Any, Optional

# Tự động nạp thư mục gốc dự án vào sys.path
PROJECT_ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.ingestion.parser import process_all_catalog_documents, LegalParser
from src.ingestion.chunker import process_all_structured_files, LegalChunker
from src.ingestion.relation_extractor import process_all_chunks, RelationExtractor
from src.ingestion.embedder import process_all_chunks_to_embeddings, LegalEmbedder


class IngestionPipeline:
    """Class điều phối toàn bộ luồng xử lý nạp dữ liệu Ingestion Pipeline."""

    def __init__(self, base_dir: Optional[str] = None) -> None:
        self.base_dir = base_dir or PROJECT_ROOT
        self.parser = LegalParser()
        self.chunker = LegalChunker()
        self.embedder = LegalEmbedder()

    def run_step_1_parse(self) -> None:
        """Bước 1: Parse tất cả các file văn bản sạch (.txt) sang dạng JSON cấu trúc."""
        print("\n==========================================")
        print("🚀 BƯỚC 1/4: PARSING VĂN BẢN PHÁP LUẬT")
        print("==========================================")
        process_all_catalog_documents(base_dir=self.base_dir)

    def run_step_2_chunk(self) -> None:
        """Bước 2: Phân đoạn tất cả các file JSON cấu trúc thành các chunk chuẩn."""
        print("\n==========================================")
        print("🚀 BƯỚC 2/4: PHÂN ĐOẠN CHUNKS VĂN BẢN")
        print("==========================================")
        process_all_structured_files(base_dir=self.base_dir)

    def run_step_3_extract_relations(self) -> None:
        """Bước 3: Bóc tách trích dẫn & quan hệ pháp lý giữa các văn bản bằng Regex."""
        print("\n==========================================")
        print("🚀 BƯỚC 3/4: BÓC TÁCH MỐI QUAN HỆ PHÁP LÝ")
        print("==========================================")
        process_all_chunks(base_dir=self.base_dir)

    def run_step_4_embed(self) -> None:
        """Bước 4: Tạo Vector Embeddings cho tất cả các chunks bằng mô hình Embedding."""
        print("\n==========================================")
        print("🚀 BƯỚC 4/4: TẠO VECTOR EMBEDDINGS")
        print("==========================================")
        process_all_chunks_to_embeddings(base_dir=self.base_dir)

    def run_full_pipeline(self) -> None:
        """Chạy toàn bộ quy trình End-to-End từ bước 1 đến bước 4."""
        print("==================================================")
        print("🌟 KHỞI CHẠY KHUNG PIPELINE CHÍNH THỨC (END-TO-END)")
        print("==================================================")
        self.run_step_1_parse()
        self.run_step_2_chunk()
        self.run_step_3_extract_relations()
        self.run_step_4_embed()
        print("\n🎉 HOÀN THÀNH TOÀN BỘ QUY TRÌNH INGESTION PIPELINE!")
