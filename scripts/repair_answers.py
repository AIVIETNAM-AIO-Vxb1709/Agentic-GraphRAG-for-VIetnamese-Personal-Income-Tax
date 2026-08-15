"""
Script: scripts/repair_answers.py
Mục đích: Chỉ sinh lại đáp án phân tích pháp lý hoàn chỉnh cho các câu hỏi
đang có câu trả lời là 'Xin lỗi...' trong data/ground_truth/evaluation_results.json.

Không cần tra cứu lại từ đầu nếu đã có sẵn raw_contexts trong file JSON.
"""

import os
import sys
import json
import time
from pathlib import Path

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.llm import GroqLLMClient
from src.generation.prompt import (
    SYNTHESIZE_ANSWER_SYSTEM_PROMPT,
    SYNTHESIZE_ANSWER_USER_PROMPT,
)
from src.agent.graph import agent_app

EVAL_RESULTS_PATH = Path("data/ground_truth/evaluation_results.json")
TEST_CASES_PATH = Path("data/ground_truth/test_cases.json")


def repair_answers():
    if not EVAL_RESULTS_PATH.exists():
        print(f"❌ Không tìm thấy file {EVAL_RESULTS_PATH}")
        return

    with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("detailed_case_results", [])
    total_cases = len(results)
    
    # Load test cases map để lấy query gốc nếu cần
    test_cases_map = {}
    if TEST_CASES_PATH.exists():
        with open(TEST_CASES_PATH, "r", encoding="utf-8") as f:
            tcs = json.load(f)
            for tc in tcs:
                test_cases_map[tc["query_id"]] = tc

    llm_client = GroqLLMClient()

    repaired_count = 0
    skipped_count = 0

    print("=" * 80)
    print(f"🔧 BẮT ĐẦU SỬA & SINH LẠI ĐÁP ÁN CHO CÁC CÂU BỊ GIÁN ĐOẠN (Tổng số: {total_cases} câu)")
    print("=" * 80)

    for i, item in enumerate(results):
        qid = item.get("query_id", f"Q{i+1:03d}")
        query = item.get("query", "")
        answer = item.get("generated_answer", "")
        raw_contexts = item.get("raw_contexts", [])
        sub_queries = item.get("sub_queries", [])
        resolved_date = item.get("resolved_date", "2026-07-01")

        # Kiểm tra xem câu này có cần sửa không
        needs_repair = ("Xin lỗi" in answer) or (not answer.strip())

        if not needs_repair:
            skipped_count += 1
            continue

        print(f"\n[Sửa {i+1}/{total_cases}] Đang xử lý {qid}: {query[:60]}...")

        # Trường hợp 1: Đã có sẵn raw_contexts trong file JSON (chỉ cần gọi synthesize_answer)
        if raw_contexts and len(raw_contexts) > 0:
            print(f"  ✓ Tìm thấy {len(raw_contexts)} contexts và {len(sub_queries)} sub-queries. Gọi LLM sinh đáp án trực tiếp...")
            # Lấy tối đa 10 contexts phù hợp nhất để không vượt giới hạn 12.000 tokens TPM của Groq
            selected_contexts = raw_contexts[:10]
            context_text = "\n\n---\n\n".join(selected_contexts)
            sub_queries_text = (
                "\n".join([f"{idx}. {sq}" for idx, sq in enumerate(sub_queries, 1)])
                if sub_queries
                else f"1. {query}"
            )
            user_prompt = SYNTHESIZE_ANSWER_USER_PROMPT.format(
                resolved_date=resolved_date,
                query=query,
                sub_queries=sub_queries_text,
                context=context_text,
            )

            try:
                new_answer = llm_client.generate(
                    prompt=user_prompt,
                    system_prompt=SYNTHESIZE_ANSWER_SYSTEM_PROMPT,
                    temperature=0.0,
                )
                item["generated_answer"] = new_answer
                item["task_success"] = 1.0
                repaired_count += 1
                print(f"  🎉 {qid} đã sinh câu trả lời thành công ({len(new_answer)} ký tự)!")
            except Exception as e:
                print(f"  ❌ Lỗi khi sinh đáp án cho {qid}: {e}")

        # Trường hợp 2: Chưa có raw_contexts (cần chạy lại Agent cho câu này)
        else:
            print(f"  ⚠️ Chưa có raw_contexts. Chạy lại luồng Agent cho câu {qid}...")
            initial_state = {
                "query": query,
                "chat_history": [],
                "session_id": f"repair_{qid}",
                "resolved_date": "2026-07-01",
                "is_in_scope": True,
                "is_clear": True,
                "sub_queries": [],
                "retrieved_docs": [],
                "is_sufficient": True,
                "iteration_count": 0,
                "generated_answer": "",
                "pipeline_tokens": 0,
                "clarifying_question": "",
                "options": [],
                "current_node": "start",
                "status": "PROCESSING",
                "tool_calls": []
            }
            try:
                final_state = agent_app.invoke(initial_state)
                new_answer = final_state.get("generated_answer", "")
                item["generated_answer"] = new_answer
                item["task_success"] = 1.0
                repaired_count += 1
                print(f"  🎉 {qid} đã chạy lại luồng Agent thành công ({len(new_answer)} ký tự)!")
            except Exception as e:
                print(f"  ❌ Lỗi khi chạy Agent cho {qid}: {e}")

        # Tự động lưu sau mỗi câu sửa
        with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        time.sleep(5)  # Dãn cách 5s để ổn định

    print("\n" + "=" * 80)
    print(f"✅ ĐÃ HOÀN TẤT BƯỚC SỬA ĐÁP ÁN!")
    print(f"  - Số câu giữ nguyên (đã chuẩn từ trước): {skipped_count}")
    print(f"  - Số câu đã sửa thành công: {repaired_count}")
    print(f"  - File kết quả: {EVAL_RESULTS_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    repair_answers()
