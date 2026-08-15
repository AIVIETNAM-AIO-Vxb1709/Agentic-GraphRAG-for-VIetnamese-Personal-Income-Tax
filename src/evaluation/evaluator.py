"""
Mô-đun evaluator: Điều phối và thực thi đánh giá toàn diện hệ thống Agentic PIT RAG
theo kiến trúc 2 Giai đoạn độc lập (Two-Phase Decoupled Evaluation):
- Giai đoạn 1: Chạy toàn bộ câu hỏi qua Agent, thu thập câu trả lời, latency, pipeline tokens,
  và tính toán toàn bộ Retrieval & Citation Metrics không phụ thuộc LLM. Lưu file vĩnh viễn.
- Nghỉ 60 giây để làm mới hoàn toàn quota TPM của Groq.
- Giai đoạn 2: Đánh giá RAGAS Metrics (Faithfulness, Answer Relevance, Semantic Correctness)
  kèm cơ chế tự động xoay vòng API Key. Hỗ trợ chạy riêng Giai đoạn 2 từ kết quả đã lưu của GĐ1.
"""

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from src.agent.graph import build_agent_graph
from src.evaluation.metrics import (
    compute_citation_metrics,
    compute_retrieval_metrics,
    evaluate_ragas_metrics,
    llm_client,
)

logger = logging.getLogger(__name__)


def extract_retrieved_chunk_ids(retrieved_docs: List[Dict[str, Any]]) -> List[str]:
    """
    Trích xuất toàn bộ danh sách chunk_id theo thứ tự từ retrieved_docs phân cấp.
    """
    chunk_ids: List[str] = []
    seen = set()

    for doc in retrieved_docs:
        for chunk in doc.get("chunks", []):
            cid = chunk.get("chunk_id")
            if cid and cid not in seen:
                seen.add(cid)
                chunk_ids.append(cid)
            # Kèm các chunk mở rộng dẫn chiếu 1-hop
            for exp_doc in chunk.get("expanded_references", []):
                for exp_chunk in exp_doc.get("chunks", []):
                    exp_cid = exp_chunk.get("chunk_id")
                    if exp_cid and exp_cid not in seen:
                        seen.add(exp_cid)
                        chunk_ids.append(exp_cid)

    return chunk_ids


def extract_raw_contexts(retrieved_docs: List[Dict[str, Any]]) -> List[str]:
    """
    Trích xuất toàn bộ nội dung text (raw contexts) từ retrieved_docs để phục vụ RAGAS,
    đảm bảo đã khử trùng lặp 100%.
    """
    contexts: List[str] = []
    seen = set()

    for doc in retrieved_docs:
        for chunk in doc.get("chunks", []):
            cid = chunk.get("chunk_id")
            content = chunk.get("text") or chunk.get("content")
            if content:
                key = cid if cid else content[:100]
                if key not in seen:
                    seen.add(key)
                    contexts.append(content)
            for exp_doc in chunk.get("expanded_references", []):
                for exp_chunk in exp_doc.get("chunks", []):
                    exp_cid = exp_chunk.get("chunk_id")
                    exp_content = exp_chunk.get("text") or exp_chunk.get("content")
                    if exp_content:
                        exp_key = exp_cid if exp_cid else exp_content[:100]
                        if exp_key not in seen:
                            seen.add(exp_key)
                            contexts.append(exp_content)

    return contexts


class AgenticPITEvaluator:
    """Bộ điều phối đánh giá toàn diện 11 metrics cho Agentic PIT theo 2 giai đoạn độc lập."""

    def __init__(self, ground_truth_path: str = "data/ground_truth/test_cases.json") -> None:
        self.ground_truth_path = ground_truth_path
        self.app = build_agent_graph()

    def load_test_cases(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Đọc danh sách test cases từ file JSON."""
        if not os.path.exists(self.ground_truth_path):
            raise FileNotFoundError(f"Không tìm thấy file Ground Truth tại: {self.ground_truth_path}")

        with open(self.ground_truth_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if limit and limit > 0:
            return data[:limit]
        return data

    def evaluate(
        self,
        limit: Optional[int] = None,
        output_file: Optional[str] = None,
        phase: str = "all",
    ) -> Dict[str, Any]:
        """
        Thực thi đánh giá toàn bộ các test cases (đồng bộ wrapper cho async evaluation).
        """
        return asyncio.run(
            self.evaluate_async(limit=limit, output_file=output_file, phase=phase)
        )

    async def evaluate_async(
        self,
        limit: Optional[int] = None,
        output_file: Optional[str] = None,
        phase: str = "all",
    ) -> Dict[str, Any]:
        """
        Thực thi đánh giá 2 giai đoạn tách biệt:
        - phase='1': Chỉ chạy Agent + Non-LLM metrics, lưu vĩnh viễn vào file JSON.
        - phase='2': Đọc kết quả đã lưu từ file JSON của Giai đoạn 1 và chỉ chạy RAGAS evaluation.
        - phase='all': Chạy Giai đoạn 1 -> Nghỉ 60s -> Chạy Giai đoạn 2.
        """
        test_cases = self.load_test_cases(limit=limit)
        total_cases = len(test_cases)
        out_path = output_file or "data/ground_truth/evaluation_results.json"

        case_results: List[Dict[str, Any]] = []
        raw_contexts_map: Dict[str, List[str]] = {}

        # ==============================================================================
        # GIAI ĐOẠN 1: Chạy Agent Pipeline & Non-LLM Metrics
        # ==============================================================================
        if phase in ("1", "all"):
            print(f"\n🚀 BẮT ĐẦU GIAI ĐOẠN 1: CHẠY AGENT PIPELINE TRÊN {total_cases} TEST CASES")
            print("=" * 80)

            for idx, tc in enumerate(test_cases, 1):
                query_id = tc.get("query_id", f"Q{idx:03d}")
                query = tc.get("query", "")
                gt_chunks = tc.get("chunks", [])

                print(f"\n[GĐ1 {idx}/{total_cases}] Đang xử lý {query_id}: \"{query[:60]}...\"")

                # 1. Đặt lại bộ đếm token trước khi chạy pipeline cho câu hỏi này
                llm_client.reset_token_usage()

                # 2. Thực thi Agentic Pipeline & Đo Latency
                start_time = time.time()
                try:
                    state_result = self.app.invoke(
                        {"original_query": query, "retrieval_count": 0}
                    )
                    latency = round(time.time() - start_time, 2)
                    final_answer = state_result.get("final_answer", "")
                    retrieved_docs = state_result.get("retrieved_docs", [])
                    task_success = 1.0 if bool(final_answer and len(final_answer.strip()) > 20) else 0.0
                except Exception as e:
                    latency = round(time.time() - start_time, 2)
                    final_answer = ""
                    retrieved_docs = []
                    task_success = 0.0
                    logger.error(f"Lỗi khi chạy query {query_id}: {e}")

                # 3. Thu thập Tổng số Token tiêu thụ cho toàn bộ pipeline của câu hỏi
                pipeline_tokens_info = llm_client.get_token_usage()
                pipeline_total_tokens = pipeline_tokens_info["total_tokens"]

                # 4. Tính Retrieval Metrics (Recall@K, MRR, nDCG@K)
                retrieved_chunk_ids = extract_retrieved_chunk_ids(retrieved_docs)
                retrieval_scores = compute_retrieval_metrics(
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    ground_truth_chunk_ids=gt_chunks,
                    k=10,
                )

                # 5. Tính Citation Metrics theo chunk_id (Citation Recall, Citation Precision)
                citation_scores = compute_citation_metrics(
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    ground_truth_chunk_ids=gt_chunks,
                )

                # 6. Lưu ngữ cảnh raw cho Giai đoạn 2
                raw_contexts = extract_raw_contexts(retrieved_docs)
                raw_contexts_map[query_id] = raw_contexts
                sub_queries = state_result.get("sub_queries", [])
                resolved_date = state_result.get("resolved_date", "2026-07-01")

                # Cấu trúc kết quả trung gian chuẩn
                case_eval = {
                    "query_id": query_id,
                    "query": query,
                    "sub_queries": sub_queries,
                    "resolved_date": resolved_date,
                    "task_success": task_success,
                    "latency_seconds": latency,
                    "pipeline_tokens": pipeline_total_tokens,
                    "recall@k": retrieval_scores["recall@k"],
                    "mrr": retrieval_scores["mrr"],
                    "ndcg@k": retrieval_scores["ndcg@k"],
                    "citation_recall": citation_scores["citation_recall"],
                    "citation_precision": citation_scores["citation_precision"],
                    "faithfulness": 0.0,
                    "answer_relevance": 0.0,
                    "semantic_correctness": 0.0,
                    "retrieved_chunk_ids": retrieved_chunk_ids,
                    "raw_contexts": raw_contexts,
                    "ground_truth_chunks": gt_chunks,
                    "generated_answer": final_answer,
                }
                case_results.append(case_eval)

                print(
                    f"  ↳ Latency: {latency}s | Pipeline Tokens: {pipeline_total_tokens} | Task Success: {task_success} | "
                    f"Recall@K: {retrieval_scores['recall@k']} | Citation Recall: {citation_scores['citation_recall']} | "
                    f"Citation Precision: {citation_scores['citation_precision']}"
                )

                # Lưu tạm thời ngay sau mỗi câu để bảo toàn vĩnh viễn dữ liệu
                temp_report = {
                    "total_evaluated_cases": idx,
                    "phase": "Phase 1 Completed",
                    "detailed_case_results": case_results,
                }
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(temp_report, f, ensure_ascii=False, indent=2)

            print("\n" + "=" * 80)
            print(f"✓ HOÀN THÀNH 100% GIAI ĐOẠN 1 TRÊN {total_cases} CÂU HỎI!")
            print(f"💾 Toàn bộ câu trả lời, latency và tokens đã được lưu vĩnh viễn vào: {out_path}")
            print("=" * 80)

            if phase == "1":
                return temp_report

            # Nghỉ 60 giây giữa 2 giai đoạn
            print("\n☕ Nghỉ 60 giây để làm mới hoàn toàn hạn mức TPM (Tokens Per Minute) của Groq API trước khi đánh giá RAGAS...")
            for remaining in range(60, 0, -10):
                print(f"⏳ Đang chờ làm mới TPM: còn {remaining} giây...")
                time.sleep(10)

        # ==============================================================================
        # GIAI ĐOẠN 2: Đánh giá RAGAS (Đọc từ file đã lưu của Giai đoạn 1 nếu chạy riêng phase 2)
        # ==============================================================================
        if phase in ("2", "all"):
            print("\n" + "=" * 80)
            print("🟢 GIAI ĐOẠN 2: ĐÁNH GIÁ RAGAS METRICS (FAITHFULNESS, ANSWER RELEVANCE, SEMANTIC CORRECTNESS)")
            print("=" * 80)

            # Nếu chạy riêng Phase 2, nạp lại kết quả đã lưu từ Giai đoạn 1
            if phase == "2":
                if not os.path.exists(out_path):
                    raise FileNotFoundError(f"Không tìm thấy file kết quả Giai đoạn 1 tại: {out_path}")
                with open(out_path, "r", encoding="utf-8") as f:
                    saved_data = json.load(f)
                case_results = saved_data.get("detailed_case_results", [])
                if limit and limit > 0:
                    case_results = case_results[:limit]
                total_cases = len(case_results)
                print(f"📂 Đã nạp thành công {total_cases} câu trả lời từ Giai đoạn 1 để đánh giá Ragas.")

            for idx, tc in enumerate(test_cases[:len(case_results)], 1):
                query_id = tc.get("query_id", f"Q{idx:03d}")
                query = tc.get("query", "")
                gt_answer = tc.get("answer", "")
                case_eval = case_results[idx - 1]
                # Nếu câu hỏi đã có điểm Answer Relevance > 0 thì giữ nguyên và chuyển sang câu tiếp theo
                if case_eval.get("answer_relevance", 0.0) > 0.0 and case_eval.get("semantic_correctness", 0.0) > 0.0:
                    print(
                        f"\n[GĐ2 {idx}/{total_cases}] ⏩ {query_id} đã có điểm: "
                        f"Answer Relevance={case_eval['answer_relevance']} | Semantic={case_eval['semantic_correctness']}"
                    )
                    continue

                final_answer = case_eval.get("generated_answer", "")
                raw_contexts = case_eval.get("raw_contexts") or raw_contexts_map.get(query_id, [])

                print(f"\n[GĐ2 {idx}/{total_cases}] Đang đánh giá RAGAS cho {query_id}: \"{query[:60]}...\"")

                ragas_scores = await evaluate_ragas_metrics(
                    query=query,
                    retrieved_contexts=raw_contexts,
                    generated_answer=final_answer,
                    ground_truth_answer=gt_answer,
                )

                case_eval["faithfulness"] = ragas_scores["faithfulness"]
                case_eval["answer_relevance"] = ragas_scores["answer_relevance"]
                case_eval["semantic_correctness"] = ragas_scores["semantic_correctness"]

                print(
                    f"  ↳ Faithfulness: {ragas_scores['faithfulness']} | "
                    f"Answer Relevance: {ragas_scores['answer_relevance']} | "
                    f"Semantic Correctness: {ragas_scores['semantic_correctness']}"
                )

                # Cập nhật liên tục vào file kết quả
                temp_report = {
                    "total_evaluated_cases": total_cases,
                    "phase": "Phase 2 in progress",
                    "detailed_case_results": case_results,
                }
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(temp_report, f, ensure_ascii=False, indent=2)

                if idx < len(case_results):
                    time.sleep(2)

        # ==============================================================================
        # 3. Tính toán điểm trung bình toàn hệ thống (Mean Metrics)
        # ==============================================================================
        avg_metrics: Dict[str, float] = {}
        metric_keys = [
            "task_success",
            "faithfulness",
            "answer_relevance",
            "semantic_correctness",
            "citation_recall",
            "citation_precision",
            "recall@k",
            "mrr",
            "ndcg@k",
            "latency_seconds",
            "pipeline_tokens",
        ]

        for k in metric_keys:
            vals = [cr.get(k, 0.0) for cr in case_results]
            avg_metrics[k] = round(sum(vals) / len(vals), 4) if vals else 0.0

        summary_report = {
            "total_evaluated_cases": total_cases,
            "average_metrics": avg_metrics,
            "detailed_case_results": case_results,
        }

        # Lưu kết quả cuối cùng ra file
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary_report, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Đã lưu kết quả đánh giá hoàn chỉnh 11 metrics vào: {out_path}")

        # In bảng tổng kết Markdown
        self.print_summary_table(avg_metrics, total_cases)

        return summary_report

    def print_summary_table(self, avg_metrics: Dict[str, float], total_cases: int) -> None:
        """In bảng tổng kết 11 metrics trực quan ra console."""
        print("\n" + "=" * 80)
        print(f"📊 BẢNG TỔNG KẾT ĐÁNH GIÁ METRICS (Tổng số test cases: {total_cases})")
        print("=" * 80)
        print(f"1.  Task Success (Tỷ lệ hoàn thành câu hỏi)     : {avg_metrics.get('task_success', 0) * 100:.2f}%")
        print(f"2.  Faithfulness (Ragas Faithfulness)             : {avg_metrics.get('faithfulness', 0):.4f} / 1.0")
        print(f"3.  Answer Relevance (Ragas Answer Relevancy)     : {avg_metrics.get('answer_relevance', 0):.4f} / 1.0")
        print(f"4.  Semantic Correctness (Ragas Semantic Sim)     : {avg_metrics.get('semantic_correctness', 0):.4f} / 1.0")
        print(f"5.  Citation Recall (Tỷ lệ thu hồi chunk_id)      : {avg_metrics.get('citation_recall', 0):.4f} / 1.0")
        print(f"6.  Citation Precision (Độ chính xác chunk_id)    : {avg_metrics.get('citation_precision', 0):.4f} / 1.0")
        print(f"7.  Recall@K (Tỷ lệ thu hồi Chunks chuẩn)         : {avg_metrics.get('recall@k', 0):.4f} / 1.0")
        print(f"8.  MRR (Mean Reciprocal Rank)                    : {avg_metrics.get('mrr', 0):.4f}")
        print(f"9.  nDCG@K (Scikit-Learn nDCG Score)              : {avg_metrics.get('ndcg@k', 0):.4f}")
        print(f"10. Latency (Thời gian xử lý trung bình)          : {avg_metrics.get('latency_seconds', 0):.2f} giây")
        print(f"11. Token Efficiency (Tổng tokens toàn bộ pipeline): {avg_metrics.get('pipeline_tokens', 0):.1f} tokens")
        print("=" * 80 + "\n")
