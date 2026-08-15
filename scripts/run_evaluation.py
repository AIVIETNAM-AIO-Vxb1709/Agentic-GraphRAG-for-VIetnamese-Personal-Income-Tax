"""
Khởi chạy quy trình đánh giá 12 metrics tự động trên tập Ground Truth.
"""

import argparse
import os
import sys

# Thêm đường dẫn thư mục gốc vào sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.evaluator import AgenticPITEvaluator


def main():
    parser = argparse.ArgumentParser(description="Chạy đánh giá 12 metrics cho Agentic PIT RAG.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Số lượng test cases cần đánh giá (mặc định đánh giá toàn bộ).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn file JSON xuất kết quả đánh giá (mặc định data/ground_truth/evaluation_results.json).",
    )
    parser.add_argument(
        "--ground_truth",
        type=str,
        default="data/ground_truth/test_cases.json",
        help="Đường dẫn file Ground Truth test cases.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        choices=["1", "2", "all"],
        default="all",
        help="Giai đoạn đánh giá: '1' (chỉ chạy Agent & lưu file), '2' (chỉ chạy Ragas từ file đã lưu), 'all' (chạy cả 2 Giai đoạn).",
    )

    args = parser.parse_args()

    evaluator = AgenticPITEvaluator(ground_truth_path=args.ground_truth)
    evaluator.evaluate(limit=args.limit, output_file=args.output, phase=args.phase)


if __name__ == "__main__":
    main()
