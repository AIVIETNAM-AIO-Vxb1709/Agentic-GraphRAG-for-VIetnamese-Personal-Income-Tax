"""
Mô-đun embedder: Trích xuất Vector Nhúng (Dense Vector Embeddings) cho các Chunks văn bản pháp luật.

Thực hiện:
- Đọc tất cả các file Chunks (.jsonl) trong data/processed/chunks/.
- Chỉ lấy 2 trường thông tin: chunk_id và text.
- Sử dụng mô hình BAAI/bge-m3 để tính toán Dense Vector (1024 chiều).
- Áp dụng chuẩn hóa L2 Normalization cho mảng vector dense.
- Lưu tất cả kết quả vào duy nhất 1 file data/processed/embeddings/embeddings.jsonl.
"""

import json
import os
import sys
from typing import List, Dict, Any, Tuple, Optional

from sentence_transformers import SentenceTransformer


def load_chunks_from_directory(chunks_dir: str) -> List[Dict[str, str]]:
    """
    Đọc tất cả các file JSONL chunks trong thư mục và chỉ lấy chunk_id và text.

    Args:
        chunks_dir: Đường dẫn thư mục chứa các file JSONL chunks.

    Returns:
        Danh sách các dictionary chứa 'chunk_id' và 'text'.
    """
    chunks: List[Dict[str, str]] = []

    if not os.path.exists(chunks_dir):
        print(f"❌ Thư mục không tồn tại: {chunks_dir}")
        return chunks

    for root, _, files in os.walk(chunks_dir):
        for file in sorted(files):
            if file.endswith(".jsonl") and not file.startswith("."):
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line_str = line.strip()
                        if line_str:
                            item = json.loads(line_str)
                            chunk_id = item.get("chunk_id")
                            text = item.get("text")
                            if chunk_id and text:
                                chunks.append(
                                    {
                                        "chunk_id": chunk_id,
                                        "text": text,
                                    }
                                )

    return chunks


class LegalEmbedder:
    """Class tạo dense embeddings cho văn bản pháp luật sử dụng BAAI/bge-m3."""

    def __init__(
        self, model_name: str = "BAAI/bge-m3", device: Optional[str] = None
    ) -> None:
        """
        Khởi tạo LegalEmbedder với mô hình BAAI/bge-m3.

        Args:
            model_name: Tên mô hình SentenceTransformer (mặc định 'BAAI/bge-m3').
            device: Thiết bị chạy ('cpu', 'cuda', 'mps'...). Nếu None sẽ tự chọn.
        """
        if device is None:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.model_name = model_name
        print(f"Đang tải mô hình nhúng {model_name} trên thiết bị [{device}]...")
        self.model = SentenceTransformer(model_name, device=device)
        print("✓ Tải mô hình nhúng thành công!\n")

    def generate_embeddings(
        self, chunks: List[Dict[str, str]], batch_size: int = 8
    ) -> List[Dict[str, Any]]:
        """
        Tạo dense vector embeddings đã chuẩn hóa L2 cho danh sách chunks.

        Args:
            chunks: Danh sách dictionary chứa 'chunk_id' và 'text'.
            batch_size: Kích thước lô tính toán.

        Returns:
            Danh sách dictionary chứa 'chunk_id' và 'dense_vector' (dạng list float).
        """
        if not chunks:
            return []

        texts = [chk["text"] for chk in chunks]
        print(f"Đang tính toán dense vectors cho {len(texts)} chunks (batch_size={batch_size})...")

        # Sinh embeddings từ SentenceTransformer (chuẩn hóa L2 tự động)
        normalized_vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        results: List[Dict[str, Any]] = []
        for chk, vec in zip(chunks, normalized_vectors):
            results.append(
                {
                    "chunk_id": chk["chunk_id"],
                    "dense_vector": vec.tolist(),
                }
            )

        return results

    def embed_query(self, query: str) -> List[float]:
        """
        Tạo dense vector embedding đã chuẩn hóa L2 cho một câu truy vấn tìm kiếm.

        Args:
            query: Văn bản câu truy vấn.

        Returns:
            Danh sách các số float (1024 chiều).
        """
        vec = self.model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        return vec.tolist()


def save_embeddings_to_jsonl(
    embeddings: List[Dict[str, Any]], output_filepath: str
) -> None:
    """
    Lưu danh sách embeddings vào file JSONL duy nhất.

    Args:
        embeddings: Danh sách các dictionary chứa 'chunk_id' và 'dense_vector'.
        output_filepath: Đường dẫn file xuất .jsonl.
    """
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    with open(output_filepath, "w", encoding="utf-8") as f:
        for item in embeddings:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"\n✓ Đã lưu {len(embeddings)} embeddings -> {output_filepath}")


def process_all_chunks_to_embeddings(base_dir: Optional[str] = None) -> None:
    """
    Hàm thực thi chính: Đọc tất cả các Chunks, sinh Dense Embeddings với BGE-M3 (L2 normalized)
    và lưu thành file duy nhất data/processed/embeddings/embeddings.jsonl.
    """
    if not base_dir:
        base_dir = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    chunks_dir = os.path.join(base_dir, "data", "processed", "chunks")
    output_filepath = os.path.join(
        base_dir, "data", "processed", "embeddings", "embeddings.jsonl"
    )

    print("=== BẮT ĐẦU QUY TRÌNH TẠO EMBEDDINGS DENSE (BGE-M3) ===")
    chunks = load_chunks_from_directory(chunks_dir)
    print(f"Tổng số chunks đã đọc từ {chunks_dir}: {len(chunks)}")

    if not chunks:
        print("❌ Không có chunk nào để xử lý.")
        return

    embedder = LegalEmbedder(model_name="BAAI/bge-m3")
    embeddings = embedder.generate_embeddings(chunks, batch_size=8)

    save_embeddings_to_jsonl(embeddings, output_filepath)
    print("🎉 Quy trình tạo Embeddings hoàn tất!")
