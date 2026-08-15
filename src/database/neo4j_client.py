"""
Mô-đun neo4j_client: Quản lý kết nối và thực thi truy vấn Cypher với Neo4j Database.

Tải các thông số cấu hình mặc định từ biến môi trường:
- NEO4J_URI (mặc định: 'bolt://localhost:7687')
- NEO4J_USER (mặc định: 'neo4j')
- NEO4J_PASSWORD (mặc định: '')
- NEO4J_DATABASE (mặc định: 'neo4j')
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable

# Tự động nạp file .env nếu có
load_dotenv()

# Cấu hình logging cho mô-đun
logger = logging.getLogger(__name__)


class Neo4jClient:
    """Client quản lý kết nối và thực thi câu lệnh Cypher tới Neo4j Graph Database."""

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ) -> None:
        """
        Khởi tạo Neo4jClient với các tham số kết nối.

        Args:
            uri: URL địa chỉ server Neo4j (bolt:// hoặc neo4j://).
            user: Tên tài khoản đăng nhập Neo4j.
            password: Mật khẩu tài khoản Neo4j.
            database: Tên cơ sở dữ liệu Neo4j cần làm việc.
        """
        load_dotenv()
        self.uri: str = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user: str = user or os.getenv("NEO4J_USER", "neo4j")
        self.password: str = password or os.getenv("NEO4J_PASSWORD", "")
        self.database: str = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self._driver: Optional[Driver] = None

    def connect(self) -> None:
        """
        Khởi tạo kết nối driver tới Neo4j và kiểm tra tính khả dụng.

        Raises:
            ServiceUnavailable: Khi không thể kết nối tới cơ sở dữ liệu Neo4j.
        """
        if self._driver is not None:
            return

        print(f"🔌 Đang kết nối tới Neo4j tại: {self.uri} (DB: '{self.database}')")
        try:
            self._driver = GraphDatabase.driver(
                self.uri, auth=(self.user, self.password)
            )
            if self.verify_connectivity():
                print("✓ Kết nối tới Neo4j Database thành công!")
            else:
                print("⚠️ Cảnh báo: Không thể xác nhận kết nối với Neo4j.")
        except Exception as e:
            logger.error(f"Lỗi khi khởi tạo Neo4j driver: {e}")
            print(f"❌ Không thể kết nối tới Neo4j tại {self.uri}: {e}")
            raise

    def verify_connectivity(self) -> bool:
        """
        Kiểm tra trạng thái kết nối thực tế tới Neo4j server.

        Returns:
            True nếu kết nối bình thường, False nếu có lỗi.
        """
        if not self._driver:
            return False
        try:
            self._driver.verify_connectivity()
            return True
        except Exception as e:
            logger.warning(f"Kiểm tra kết nối Neo4j thất bại: {e}")
            return False

    def close(self) -> None:
        """Đóng kết nối Neo4j driver an toàn."""
        if self._driver is not None:
            try:
                self._driver.close()
                print("🔒 Đã đóng kết nối Neo4j thành công.")
            except Exception as e:
                logger.error(f"Lỗi khi đóng driver Neo4j: {e}")
            finally:
                self._driver = None

    def __enter__(self) -> "Neo4jClient":
        """Hỗ trợ Context Manager: tự động kết nối khi vào khối 'with'."""
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Hỗ trợ Context Manager: tự động đóng kết nối khi thoát khối 'with'."""
        self.close()

    def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None,
        database: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Thực thi một câu truy vấn Cypher (đọc/ghi) và trả về danh sách dict kết quả.

        Args:
            query: Câu truy vấn Cypher.
            parameters: Từ điển các tham số truyền vào Cypher (ngừa Cypher injection).
            database: Tên cơ sở dữ liệu (nếu khác mặc định).

        Returns:
            Danh sách kết quả dưới dạng List[Dict[str, Any]].
        """
        if not self._driver:
            self.connect()

        target_db = database or self.database
        params = parameters or {}

        try:
            with self._driver.session(database=target_db) as session:
                result = session.run(query, params)
                return [record.data() for record in result]
        except Neo4jError as e:
            logger.error(f"Lỗi Cypher execution: {e.code} - {e.message}")
            print(f"❌ Lỗi thực thi Cypher: {e.message}")
            raise
        except Exception as e:
            logger.error(f"Lỗi truy vấn Neo4j: {e}")
            print(f"❌ Lỗi khi gọi Neo4j: {e}")
            raise

    def execute_batch(
        self,
        query: str,
        batch_data: List[Dict[str, Any]],
        param_key: str = "batch",
        batch_size: int = 1000,
        database: Optional[str] = None,
    ) -> int:
        """
        Thực thi câu lệnh Cypher nạp dữ liệu theo lô lớn (UNWIND $batch AS row ...).

        Args:
            query: Câu truy vấn Cypher nạp lô (VD: UNWIND $batch AS row CREATE ...).
            batch_data: Danh sách các dict dữ liệu cần nạp.
            param_key: Tên biến lô trong Cypher (mặc định 'batch').
            batch_size: Số lượng phần tử xử lý mỗi giao dịch (mặc định 1000).
            database: Tên cơ sở dữ liệu.

        Returns:
            Tổng số bản ghi đã thực thi thành công.
        """
        if not batch_data:
            return 0

        if not self._driver:
            self.connect()

        target_db = database or self.database
        total_records = len(batch_data)
        processed_count = 0

        for i in range(0, total_records, batch_size):
            chunk = batch_data[i : i + batch_size]
            params = {param_key: chunk}

            try:
                with self._driver.session(database=target_db) as session:
                    session.run(query, params)
                    processed_count += len(chunk)
            except Exception as e:
                logger.error(f"Lỗi khi thực thi batch (từ {i} đến {i + len(chunk)}): {e}")
                print(f"❌ Lỗi nạp lô Neo4j tại vị trí {i}: {e}")
                raise

        return processed_count

