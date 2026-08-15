"""
Mô-đun loader: Nạp dữ liệu Nodes (Document, Chunk), thuộc tính (kèm Dense Vector 1024D) 
và các Cạnh quan hệ pháp lý vào Neo4j Graph Database.

Sử dụng câu lệnh Cypher UNWIND $batch để xử lý nạp lô số lượng lớn (Batch Processing) 
giúp tối ưu tốc độ nạp dữ liệu.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

try:
    from tqdm import tqdm
except ImportError:
    # Fallback đơn giản nếu tqdm chưa được cài đặt
    def tqdm(iterable, desc=None, **kwargs):
        if desc:
            print(f"⏳ {desc}...")
        return iterable


logger = logging.getLogger(__name__)


class Neo4jLoader:
    """Bộ nạp dữ liệu Nodes (Document, Chunk) và Edges (BELONGS_TO, REFERENCES...) vào Neo4j."""

    def __init__(self, client, batch_size: int = 500) -> None:
        """
        Khởi tạo Neo4jLoader.

        Args:
            client: Đối tượng Neo4jClient đã khởi tạo.
            batch_size: Số lượng bản ghi xử lý mỗi lô (mặc định 500).
        """
        self.client = client
        self.batch_size = batch_size

    def load_documents(self, catalog_path: str) -> None:
        """
        Nạp tất cả danh mục văn bản (Nodes :Document) từ file catalog documents.json.

        Args:
            catalog_path: Đường dẫn tới file data/catalog/documents.json.
        """
        if not os.path.exists(catalog_path):
            print(f"⚠️ Không tìm thấy file catalog tại: {catalog_path}")
            return

        print(f"📄 Đang nạp Nodes :Document từ {catalog_path}...")
        with open(catalog_path, "r", encoding="utf-8") as f:
            doc_list = json.load(f)

        if not doc_list:
            print("⚠️ Danh mục văn bản rỗng.")
            return

        cypher = """
        UNWIND $batch AS row
        MERGE (d:Document {doc_id: row.doc_id})
        SET d.official_number = row.official_number,
            d.title = row.title,
            d.doc_type = row.doc_type,
            d.effective_date = row.effective_date,
            d.expiration_date = row.expiration_date
        """

        clean_docs = []
        for doc in doc_list:
            if doc.get("doc_id"):
                clean_docs.append(
                    {
                        "doc_id": doc.get("doc_id"),
                        "official_number": doc.get("official_number", ""),
                        "title": doc.get("title", ""),
                        "doc_type": doc.get("doc_type", ""),
                        "effective_date": doc.get("effective_date"),
                        "expiration_date": doc.get("expiration_date"),
                    }
                )

        count = self.client.execute_batch(
            cypher, clean_docs, param_key="batch", batch_size=self.batch_size
        )
        print(f"  ↳ ✓ Đã nạp {count} Nodes :Document.")

    def load_document_relations(self, catalog_path: str) -> None:
        """
        Nạp các mối quan hệ pháp lý cấp Văn bản (:GUIDED_BY, :IMPLEMENTED_BY, :AMENDED_BY, :REPLACED_BY) 
        từ file catalog documents.json.

        Args:
            catalog_path: Đường dẫn tới file data/catalog/documents.json.
        """
        if not os.path.exists(catalog_path):
            print(f"⚠️ Không tìm thấy file catalog tại: {catalog_path}")
            return

        print(f"🔗 Đang nạp quan hệ cấp Văn bản từ {catalog_path}...")
        with open(catalog_path, "r", encoding="utf-8") as f:
            doc_list = json.load(f)

        rel_configs = [
            ("guided_by", "GUIDED_BY"),
            ("implemented_by", "IMPLEMENTED_BY"),
            ("amended_by", "AMENDED_BY"),
        ]

        # 1. Mối quan hệ danh sách (guided_by, implemented_by, amended_by)
        for field, rel_type in rel_configs:
            batch_pairs = []
            for doc in doc_list:
                src_id = doc.get("doc_id")
                targets = doc.get(field, [])
                if src_id and isinstance(targets, list):
                    for target_id in targets:
                        batch_pairs.append({"src_id": src_id, "target_id": target_id})

            if batch_pairs:
                cypher = f"""
                UNWIND $batch AS row
                MATCH (src:Document {{doc_id: row.src_id}})
                MATCH (target:Document {{doc_id: row.target_id}})
                MERGE (src)-[:{rel_type}]->(target)
                """
                count = self.client.execute_batch(
                    cypher, batch_pairs, param_key="batch", batch_size=self.batch_size
                )
                print(f"  ↳ ✓ Đã nạp {count} Cạnh :{rel_type}.")

        # 2. Mối quan hệ thay thế (replaced_by - đơn lẻ)
        replaced_pairs = []
        for doc in doc_list:
            src_id = doc.get("doc_id")
            rep_id = doc.get("replaced_by")
            if src_id and rep_id:
                replaced_pairs.append({"src_id": src_id, "target_id": rep_id})

        if replaced_pairs:
            cypher = """
            UNWIND $batch AS row
            MATCH (src:Document {doc_id: row.src_id})
            MATCH (target:Document {doc_id: row.target_id})
            MERGE (src)-[:REPLACED_BY]->(target)
            """
            count = self.client.execute_batch(
                cypher, replaced_pairs, param_key="batch", batch_size=self.batch_size
            )
            print(f"  ↳ ✓ Đã nạp {count} Cạnh :REPLACED_BY.")

    def load_chunks(self, chunks_dir: str) -> None:
        """
        Quét tất cả các file JSONL trong thư mục chunks/ để nạp Nodes :Chunk 
        và Cạnh (:Chunk)-[:BELONGS_TO]->(:Document).

        Args:
            chunks_dir: Đường dẫn tới thư mục data/processed/chunks/.
        """
        if not os.path.exists(chunks_dir):
            print(f"⚠️ Không tìm thấy thư mục chunks tại: {chunks_dir}")
            return

        print(f"📦 Đang nạp Nodes :Chunk từ thư mục {chunks_dir}...")
        all_chunks: List[Dict[str, Any]] = []

        for root, _, files in os.walk(chunks_dir):
            for file in sorted(files):
                if file.endswith(".jsonl") and not file.startswith("."):
                    file_path = os.path.join(root, file)
                    with open(file_path, "r", encoding="utf-8") as f:
                        for line in f:
                            line_str = line.strip()
                            if line_str:
                                item = json.loads(line_str)
                                if item.get("chunk_id") and item.get("doc_id"):
                                    levels_val = item.get("levels", {})
                                    levels_json = (
                                        json.dumps(levels_val, ensure_ascii=False)
                                        if isinstance(levels_val, dict)
                                        else str(levels_val)
                                    )
                                    all_chunks.append(
                                        {
                                            "chunk_id": item.get("chunk_id"),
                                            "doc_id": item.get("doc_id"),
                                            "official_number": item.get("official_number", ""),
                                            "text": item.get("text", ""),
                                            "effective_date": item.get("effective_date"),
                                            "expiration_date": item.get("expiration_date"),
                                            "levels": levels_json,
                                        }
                                    )

        if not all_chunks:
            print("⚠️ Không tìm thấy dữ liệu chunk nào.")
            return

        print(f"  ↳ Đã quét {len(all_chunks)} chunks. Đang nạp vào Neo4j...")
        cypher = """
        UNWIND $batch AS row
        MERGE (c:Chunk {chunk_id: row.chunk_id})
        SET c.doc_id = row.doc_id,
            c.official_number = row.official_number,
            c.text = row.text,
            c.effective_date = row.effective_date,
            c.expiration_date = row.expiration_date,
            c.levels = row.levels
        WITH c, row
        MERGE (d:Document {doc_id: row.doc_id})
        MERGE (c)-[:BELONGS_TO]->(d)
        """

        count = self.client.execute_batch(
            cypher, all_chunks, param_key="batch", batch_size=self.batch_size
        )
        print(f"  ↳ ✓ Đã nạp thành công {count} Nodes :Chunk và Cạnh :BELONGS_TO.")

    def load_documents_and_chunks(self, chunks_dir: str) -> None:
        """Phương thức hỗ trợ tương thích ngược: nạp chunks từ thư mục."""
        self.load_chunks(chunks_dir)

    def load_embeddings(self, embeddings_file: str) -> None:
        """
        Nạp mảng Dense Vector 1024 chiều vào thuộc tính `dense_vector` của từng Node :Chunk.

        Args:
            embeddings_file: Đường dẫn file data/processed/embeddings/embeddings.jsonl.
        """
        if not os.path.exists(embeddings_file):
            print(f"⚠️ Không tìm thấy file embeddings tại: {embeddings_file}")
            return

        print(f"🧬 Đang nạp Dense Vector Embeddings (1024D) từ {embeddings_file}...")
        embeddings_data: List[Dict[str, Any]] = []

        with open(embeddings_file, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    item = json.loads(line_str)
                    chunk_id = item.get("chunk_id")
                    dense_vec = item.get("dense_vector")
                    if chunk_id and dense_vec:
                        embeddings_data.append(
                            {
                                "chunk_id": chunk_id,
                                "dense_vector": dense_vec,
                            }
                        )

        if not embeddings_data:
            print("⚠️ Không có vector nhúng nào để nạp.")
            return

        print(f"  ↳ Đã quét {len(embeddings_data)} vectors. Đang gán vào Nodes :Chunk...")
        cypher = """
        UNWIND $batch AS row
        MATCH (c:Chunk {chunk_id: row.chunk_id})
        SET c.dense_vector = row.dense_vector
        """

        count = self.client.execute_batch(
            cypher, embeddings_data, param_key="batch", batch_size=self.batch_size
        )
        print(f"  ↳ ✓ Đã gán thành công Dense Vector (1024D) cho {count} Nodes :Chunk.")

    def load_references(self, references_file: str) -> None:
        """
        Nạp tất cả các quan hệ trích dẫn (:Chunk)-[:REFERENCES {evidence}]->(:Chunk) 
        từ file references.jsonl.

        Args:
            references_file: Đường dẫn file data/processed/relations/references.jsonl.
        """
        if not os.path.exists(references_file):
            print(f"⚠️ Không tìm thấy file references tại: {references_file}")
            return

        print(f"🔗 Đang nạp Cạnh trích dẫn :REFERENCES từ {references_file}...")
        references_data: List[Dict[str, Any]] = []

        with open(references_file, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    item = json.loads(line_str)
                    chunk_id = item.get("chunk_id")
                    target_id = item.get("target_id")
                    evidence = item.get("evidence", "")
                    if chunk_id and target_id:
                        references_data.append(
                            {
                                "chunk_id": chunk_id,
                                "target_id": target_id,
                                "evidence": evidence,
                            }
                        )

        if not references_data:
            print("⚠️ Không có trích dẫn pháp lý nào để nạp.")
            return

        print(f"  ↳ Đã đọc {len(references_data)} trích dẫn. Đang nạp vào Neo4j...")
        cypher = """
        UNWIND $batch AS row
        MATCH (src:Chunk {chunk_id: row.chunk_id})
        MATCH (target:Chunk {chunk_id: row.target_id})
        MERGE (src)-[r:REFERENCES]->(target)
        SET r.evidence = row.evidence
        """

        count = self.client.execute_batch(
            cypher, references_data, param_key="batch", batch_size=self.batch_size
        )
        print(f"  ↳ ✓ Đã nạp thành công {count} Cạnh :REFERENCES.")

    def validate(self) -> Dict[str, int]:
        """
        Kiểm tra và nghiệm thu số lượng dữ liệu đã nạp trong Neo4j Database.

        Returns:
            Dictionary chứa số lượng từng loại Node và Cạnh trong Neo4j.
        """
        print("\n📊 ĐANG KIỂM TRA & NGHIỆM THU DỮ LIỆU TRÊN NEO4J...")
        queries = {
            "documents": "MATCH (d:Document) RETURN count(d) AS count",
            "chunks": "MATCH (c:Chunk) RETURN count(c) AS count",
            "embedded_chunks": "MATCH (c:Chunk) WHERE c.dense_vector IS NOT NULL RETURN count(c) AS count",
            "belongs_to_edges": "MATCH ()-[r:BELONGS_TO]->() RETURN count(r) AS count",
            "references_edges": "MATCH ()-[r:REFERENCES]->() RETURN count(r) AS count",
            "guided_by_edges": "MATCH ()-[r:GUIDED_BY]->() RETURN count(r) AS count",
            "implemented_by_edges": "MATCH ()-[r:IMPLEMENTED_BY]->() RETURN count(r) AS count",
            "amended_by_edges": "MATCH ()-[r:AMENDED_BY]->() RETURN count(r) AS count",
            "replaced_by_edges": "MATCH ()-[r:REPLACED_BY]->() RETURN count(r) AS count",
        }

        stats: Dict[str, int] = {}
        for key, cypher in queries.items():
            try:
                res = self.client.execute_query(cypher)
                count_val = res[0].get("count", 0) if res else 0
                stats[key] = count_val
            except Exception as e:
                logger.warning(f"Lỗi khi đếm thống kê '{key}': {e}")
                stats[key] = 0

        print("==================================================")
        print("📈 BẢNG TỔNG HỢP NẠP DỮ LIỆU NEO4J GRAPH DATABASE:")
        print(f"  • Số Node :Document                : {stats.get('documents', 0):,}")
        print(f"  • Số Node :Chunk                   : {stats.get('chunks', 0):,}")
        print(f"  • Số Chunk đã gán Vector (1024D)  : {stats.get('embedded_chunks', 0):,}")
        print(f"  • Số Cạnh :BELONGS_TO              : {stats.get('belongs_to_edges', 0):,}")
        print(f"  • Số Cạnh :REFERENCES              : {stats.get('references_edges', 0):,}")
        print(f"  • Số Cạnh :GUIDED_BY               : {stats.get('guided_by_edges', 0):,}")
        print(f"  • Số Cạnh :IMPLEMENTED_BY          : {stats.get('implemented_by_edges', 0):,}")
        print(f"  • Số Cạnh :AMENDED_BY              : {stats.get('amended_by_edges', 0):,}")
        print(f"  • Số Cạnh :REPLACED_BY             : {stats.get('replaced_by_edges', 0):,}")
        print("==================================================")

        return stats

    def load_all(
        self,
        catalog_path: str,
        chunks_dir: str,
        embeddings_file: str,
        references_file: str,
    ) -> None:
        """
        Thực thi toàn bộ quy trình nạp dữ liệu tuần tự từ Catalog ➔ Chunks ➔ Embeddings ➔ References ➔ Validate.

        Args:
            catalog_path: Đường dẫn file catalog/documents.json.
            chunks_dir: Đường dẫn thư mục processed/chunks/.
            embeddings_file: Đường dẫn file processed/embeddings/embeddings.jsonl.
            references_file: Đường dẫn file processed/relations/references.jsonl.
        """
        print("🚀 BẮT ĐẦU QUY TRÌNH NẠP DỮ LIỆU TOÀN DIỆN VÀO NEO4J DATABASE...")
        self.load_documents(catalog_path)
        self.load_document_relations(catalog_path)
        self.load_chunks(chunks_dir)
        self.load_embeddings(embeddings_file)
        self.load_references(references_file)
        self.validate()
        print("🎉 QUY TRÌNH NẠP DỮ LIỆU HOÀN TẤT!")

