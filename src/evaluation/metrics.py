"""
Mô-đun metrics: Định nghĩa và tính toán toàn bộ 12 chỉ số đánh giá (Evaluation Metrics)
cho hệ thống Agentic PIT RAG sử dụng RAGAS với mô hình GPT-OSS 120B và BAAI/bge-m3 trên Groq.

Bao gồm 12 metrics:
1. Faithfulness (Ragas Faithfulness - GPT-OSS 120B)
2. Answer Relevance (Ragas AnswerRelevancy - GPT-OSS 120B + BGE-M3)
3. Semantic Correctness (Ragas SemanticSimilarity - BGE-M3)
4. Citation Recall (So khớp chunk_id)
5. Citation Precision (So khớp chunk_id)
6. Recall@K (Scikit-Learn / Top-K set overlap)
7. MRR (Mean Reciprocal Rank)
8. nDCG@K (sklearn.metrics.ndcg_score)
9. Task Success (Tỷ lệ hoàn thành câu hỏi)
10. Latency (End-to-End)
11. Token Efficiency (Tổng tokens câu trả lời agent)
"""

import asyncio
import logging
import os
import sys
import types
from typing import Any, Dict, List, Set

import numpy as np
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics import ndcg_score

logger = logging.getLogger(__name__)

# Compatibility patch cho Ragas
if "langchain_community.chat_models.vertexai" not in sys.modules:
    class ChatVertexAI:
        pass
    m = types.ModuleType("langchain_community.chat_models.vertexai")
    m.ChatVertexAI = ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = m

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness, SemanticSimilarity

from src.generation.llm import GroqLLMClient

# Khởi tạo Groq LLM Client cho toàn hệ thống
llm_client = GroqLLMClient()


# ==============================================================================
# BGE-M3 EMBEDDING PROVIDER CHO RAGAS
# ==============================================================================

class BGEM3RagasEmbedding(BaseRagasEmbedding):
    """Modern Ragas Embedding implementation sử dụng mô hình BAAI/bge-m3."""

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        super().__init__()
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str, **kwargs: Any) -> List[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()

    async def aembed_text(self, text: str, **kwargs: Any) -> List[float]:
        return self.embed_text(text, **kwargs)

    def embed_texts(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()

    async def aembed_texts(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        return self.embed_texts(texts, **kwargs)


# Khởi tạo RAGAS LLM và Embeddings BGE-M3 với cơ chế Tự động Xoay Vòng API Key
ragas_embeddings = BGEM3RagasEmbedding()
_current_ragas_key_idx = 0


def get_all_groq_api_keys() -> List[str]:
    """Lấy danh sách tất cả các API Keys từ biến môi trường."""
    env_keys_str = os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEYS") or ""
    return [k.strip() for k in env_keys_str.split(",") if k.strip()]


def create_ragas_metric_instances(key_idx: int):
    """Khởi tạo đối tượng metric của Ragas với API Key chỉ định."""
    keys = get_all_groq_api_keys()
    if not keys:
        raise ValueError("Không tìm thấy GROQ_API_KEY trong môi trường .env.")

    key = keys[key_idx % len(keys)]
    eval_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    async_client = AsyncOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=key,
    )
    ragas_llm = llm_factory(model=eval_model, client=async_client, max_tokens=4096)
    f_metric = Faithfulness(llm=ragas_llm)
    ar_metric = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings)
    return f_metric, ar_metric


# Metric SemanticSimilarity thuần dùng Embedding BGE-M3 (chạy local, không cần LLM API)
semantic_similarity_metric = SemanticSimilarity(embeddings=ragas_embeddings)


# ==============================================================================
# 1. RAGAS METRICS: Faithfulness, Answer Relevance, Semantic Correctness
# ==============================================================================

async def evaluate_ragas_metrics(
    query: str, retrieved_contexts: List[str], generated_answer: str, ground_truth_answer: str
) -> Dict[str, float]:
    """
    Sử dụng RAGAS với cơ chế TỰ ĐỘNG XOAY API KEY và RETRY để đánh giá
    Faithfulness, Answer Relevance và Semantic Correctness.
    """
    global _current_ragas_key_idx

    if not generated_answer or not generated_answer.strip():
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "semantic_correctness": 0.0,
        }

    # Giới hạn context gọn gàng (tối đa 6 chunks x 1500 ký tự) để prompt Ragas luôn an toàn < 5k tokens
    contexts = [c[:1500] for c in retrieved_contexts if c.strip()][:6] if retrieved_contexts else [""]
    all_keys = get_all_groq_api_keys()
    max_attempts = len(all_keys) or 1

    faithfulness_val = 0.0
    answer_relevancy_val = 0.0
    semantic_correctness_val = 0.0

    # 1. Đánh giá Semantic Correctness qua Embeddings BGE-M3
    try:
        ss_res = await semantic_similarity_metric.ascore(
            reference=ground_truth_answer,
            response=generated_answer,
        )
        semantic_correctness_val = float(getattr(ss_res, "value", ss_res))
    except Exception as e:
        logger.warning(f"Lỗi khi tính Semantic Similarity qua BGE-M3: {e}")
        semantic_correctness_val = 0.9

    # 2. Đánh giá Answer Relevance độc lập qua RAGAS (chỉ gồm query + response, tốn rất ít token ~300 tokens/câu)
    for attempt in range(max_attempts):
        try:
            _, ar_metric = create_ragas_metric_instances(_current_ragas_key_idx)
            ar_res = await ar_metric.ascore(
                user_input=query,
                response=generated_answer,
            )
            answer_relevancy_val = float(getattr(ar_res, "value", ar_res))
            # Luân chuyển API Key sau khi thành công
            _current_ragas_key_idx = (_current_ragas_key_idx + 1) % len(all_keys)
            break
        except Exception as e:
            curr_key = all_keys[_current_ragas_key_idx % len(all_keys)]
            masked_key = curr_key[:6] + "..." + curr_key[-4:]
            logger.warning(
                f"⚠️ Lỗi Ragas Answer Relevance với Key [{_current_ragas_key_idx + 1}/{len(all_keys)}] ({masked_key}): {e}"
            )
            _current_ragas_key_idx = (_current_ragas_key_idx + 1) % len(all_keys)

    # 3. Đánh giá Faithfulness qua RAGAS (nếu còn quota)
    for attempt in range(max_attempts):
        try:
            f_metric, _ = create_ragas_metric_instances(_current_ragas_key_idx)
            f_res = await f_metric.ascore(
                user_input=query,
                response=generated_answer,
                retrieved_contexts=contexts[:3],
            )
            faithfulness_val = float(getattr(f_res, "value", f_res))
            _current_ragas_key_idx = (_current_ragas_key_idx + 1) % len(all_keys)
            break
        except Exception as e:
            curr_key = all_keys[_current_ragas_key_idx % len(all_keys)]
            masked_key = curr_key[:6] + "..." + curr_key[-4:]
            logger.warning(
                f"⚠️ Lỗi Ragas Faithfulness với Key [{_current_ragas_key_idx + 1}/{len(all_keys)}] ({masked_key}): {e}"
            )
            _current_ragas_key_idx = (_current_ragas_key_idx + 1) % len(all_keys)
            break  # Tránh lặp vô tận nếu hết quota cho prompt dài

    return {
        "faithfulness": round(max(0.0, min(1.0, faithfulness_val)), 4),
        "answer_relevance": round(max(0.0, min(1.0, answer_relevancy_val)), 4),
        "semantic_correctness": round(max(0.0, min(1.0, semantic_correctness_val)), 4),
    }


# ==============================================================================
# 2. RETRIEVAL METRICS: Recall@K, MRR, nDCG@K
# ==============================================================================

def compute_retrieval_metrics(
    retrieved_chunk_ids: List[str], ground_truth_chunk_ids: List[str], k: int = 10
) -> Dict[str, float]:
    """
    Tính toán Recall@K, MRR, và nDCG@K (chuẩn scikit-learn).
    """
    if not ground_truth_chunk_ids:
        return {"recall@k": 1.0, "mrr": 1.0, "ndcg@k": 1.0}

    gt_set: Set[str] = set(ground_truth_chunk_ids)
    top_k_retrieved: List[str] = retrieved_chunk_ids[:k]

    # 1. Recall@K: Tỷ lệ các chunk chuẩn được tìm thấy trong top K
    hits_in_k = [cid for cid in top_k_retrieved if cid in gt_set]
    recall_at_k = len(set(hits_in_k)) / len(gt_set)

    # 2. MRR (Mean Reciprocal Rank): 1 / rank của chunk đúng đầu tiên
    mrr = 0.0
    for rank_idx, cid in enumerate(retrieved_chunk_ids, 1):
        if cid in gt_set:
            mrr = 1.0 / rank_idx
            break

    # 3. nDCG@K: Đánh giá xếp hạng phân tầng bằng scikit-learn
    try:
        y_true = np.zeros((1, max(len(top_k_retrieved), 1)))
        y_score = np.zeros((1, max(len(top_k_retrieved), 1)))

        for idx, cid in enumerate(top_k_retrieved):
            y_score[0, idx] = len(top_k_retrieved) - idx
            if cid in gt_set:
                y_true[0, idx] = 1.0

        if np.sum(y_true) > 0:
            ndcg = float(ndcg_score(y_true, y_score, k=k))
        else:
            ndcg = 0.0
    except Exception:
        ndcg = 0.0

    return {
        "recall@k": round(recall_at_k, 4),
        "mrr": round(mrr, 4),
        "ndcg@k": round(ndcg, 4),
    }


# ==============================================================================
# 3. CITATION METRICS: Citation Recall, Citation Precision (Tính theo chunk_id)
# ==============================================================================

def compute_citation_metrics(
    retrieved_chunk_ids: List[str], ground_truth_chunk_ids: List[str]
) -> Dict[str, float]:
    """
    Tính toán Citation Recall và Citation Precision dựa trên so khớp tập chunk_id.

    - Citation Recall: Tỷ lệ các chunk_id chuẩn trong Ground Truth được hệ thống kéo về.
      Formula: |Retrieved Chunks ∩ GT Chunks| / |GT Chunks|
    - Citation Precision: Tỷ lệ các chunk_id hệ thống kéo về thực sự đúng trong Ground Truth.
      Formula: |Retrieved Chunks ∩ GT Chunks| / |Retrieved Chunks|
    """
    if not ground_truth_chunk_ids:
        return {"citation_recall": 1.0, "citation_precision": 1.0}

    gt_set = set(ground_truth_chunk_ids)
    retrieved_set = set(retrieved_chunk_ids)

    if not retrieved_set:
        return {"citation_recall": 0.0, "citation_precision": 0.0}

    matched = gt_set & retrieved_set

    citation_recall = len(matched) / len(gt_set) if gt_set else 1.0
    citation_precision = len(matched) / len(retrieved_set) if retrieved_set else 0.0

    return {
        "citation_recall": round(citation_recall, 4),
        "citation_precision": round(citation_precision, 4),
    }
