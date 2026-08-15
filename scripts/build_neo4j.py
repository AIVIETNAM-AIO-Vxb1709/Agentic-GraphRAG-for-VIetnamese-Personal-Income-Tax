"""
Script thực thi Xây dựng Đồ thị Tri thức Neo4j.
"""

import os
import sys

# Tự động nạp thư mục gốc dự án vào sys.path
PROJECT_ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.database.neo4j_client import Neo4jClient
from src.database.schema import GraphSchema
from src.database.loader import Neo4jLoader


def main() -> None:
    print("==================================================")
    print("🕸️ XÂY DỰNG NGHỊ ĐỊNH & LUẬT THUẾ KNOWLEDGE GRAPH (NEO4J)")
    print("==================================================")

    client = Neo4jClient()
    client.connect()

    GraphSchema.apply_schema(client)

    loader = Neo4jLoader(client)
    catalog_path = os.path.join(PROJECT_ROOT, "data", "catalog", "documents.json")
    chunks_dir = os.path.join(PROJECT_ROOT, "data", "processed", "chunks")
    embeddings_file = os.path.join(PROJECT_ROOT, "data", "processed", "embeddings", "embeddings.jsonl")
    references_file = os.path.join(PROJECT_ROOT, "data", "processed", "relations", "references.jsonl")

    loader.load_all(
        catalog_path=catalog_path,
        chunks_dir=chunks_dir,
        embeddings_file=embeddings_file,
        references_file=references_file,
    )

    client.close()
    print("\n🎉 HOÀN THÀNH XÂY DỰNG ĐỒ THỊ TRI THỨC NEO4J!")


if __name__ == "__main__":
    main()
