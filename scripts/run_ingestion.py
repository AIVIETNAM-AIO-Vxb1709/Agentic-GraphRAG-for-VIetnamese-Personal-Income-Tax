
"""
Thực thi quy trình Nạp Dữ liệu (Ingestion Pipeline Runner).
"""

import os
import sys
import argparse

# Tự động nạp thư mục gốc dự án vào sys.path
PROJECT_ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.ingestion.pipeline import IngestionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Script thực thi Ingestion Pipeline cho dữ liệu Thuế TNCN & Quản lý thuế."
    )
    parser.add_argument(
        "--step",
        choices=["parse", "chunk", "relations", "embed", "all"],
        default="all",
        help="Chọn bước cần chạy (parse, chunk, relations, embed, hoặc all). Mặc định 'all'.",
    )

    args = parser.parse_args()
    pipeline = IngestionPipeline(base_dir=PROJECT_ROOT)

    if args.step == "parse":
        pipeline.run_step_1_parse()
    elif args.step == "chunk":
        pipeline.run_step_2_chunk()
    elif args.step == "relations":
        pipeline.run_step_3_extract_relations()
    elif args.step == "embed":
        pipeline.run_step_4_embed()
    elif args.step == "all":
        pipeline.run_full_pipeline()


if __name__ == "__main__":
    main()
