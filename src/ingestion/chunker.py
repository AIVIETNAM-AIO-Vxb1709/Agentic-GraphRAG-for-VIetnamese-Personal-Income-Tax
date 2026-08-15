"""
Module chunker: Chia chunk văn bản pháp luật dựa trên dữ liệu cấu trúc JSON.

Thực hiện:
- Sử dụng tokenizer BAAI/bge-m3 để đếm token chính xác.
- Giới hạn kích thước 1 chunk tối đa 1024 tokens.
- Áp dụng chiến lược phân tách hạ cấp linh hoạt (Subdivision Rule):
  Bắt đầu từ cấp Điều, nếu > 1024 tokens VÀ có cấp cháu (2 cấp phía dưới) thì hạ xuống cấp con.
- Gom toàn bộ văn bản của các cấp con/cháu bên trong phần tử nếu cấp đó không bị hạ cấp.
- Đặt chunk_id theo mã chuẩn ngắn gọn (A: Article, C: Clause, P: Point, SP: Subpoint).
- Tối giản trường 'levels' chỉ chứa number/label định danh.
- Trích xuất mốc thời gian muộn nhất từ Footnotes [n] làm effective_date (fallback về catalog nếu không có).
- Xóa tất cả các ký hiệu [n] khỏi trường text của Chunk.
- Xuất file kết quả ra data/processed/chunks/ dạng JSONL.
"""

import json
import os
import re
import unicodedata
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

from transformers import AutoTokenizer


def parse_vietnamese_date(text: str) -> Optional[str]:
    """
    Trích xuất ngày hiệu lực chuẩn xác từ các cụm từ:
    - 'có hiệu lực [kể] từ ngày DD tháng MM năm YYYY'
    - 'có hiệu lực [kể] từ ngày DD/MM/YYYY'
    """
    if not text:
        return None

    dates: List[datetime] = []

    # Pattern 1: có hiệu lực [kể] từ ngày DD tháng MM năm YYYY
    pattern1 = r"có\s+hiệu\s+lực(?:\s+thi\s+hành)?(?:\s+kể)?\s+từ\s+ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})"
    for m in re.finditer(pattern1, text, re.IGNORECASE):
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dates.append(datetime(year, month, day))
        except ValueError:
            pass

    # Pattern 2: có hiệu lực [kể] từ ngày DD/MM/YYYY hoặc DD-MM-YYYY
    pattern2 = r"có\s+hiệu\s+lực(?:\s+thi\s+hành)?(?:\s+kể)?\s+từ\s+ngày\s+(\d{1,2})[\/\-](\d{1,2})[\/\-](\d{4})"
    for m in re.finditer(pattern2, text, re.IGNORECASE):
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dates.append(datetime(year, month, day))
        except ValueError:
            pass

    if not dates:
        return None

    latest_date = max(dates)
    return latest_date.strftime("%Y-%m-%d")


def extract_footnote_effective_date(
    text: str, footnotes: List[Dict[str, Any]], fallback_date: Optional[str]
) -> Tuple[Optional[str], str]:
    """
    Quét ký hiệu chú thích [n] trong văn bản chunk, tra cứu mốc thời gian hiệu lực trong footnotes.
    Trả về Tuple (effective_date_muộn_nhất, clean_text_đã_xóa_[n]).
    """
    if not text:
        return fallback_date, ""

    fn_numbers = re.findall(r"\[(\d+)\]", text)
    extracted_dates: List[str] = []

    if fn_numbers and footnotes:
        fn_map = {fn.get("number"): fn.get("text", "") for fn in footnotes if "number" in fn}
        for num_str in fn_numbers:
            num = int(num_str)
            if num in fn_map:
                fn_text = fn_map[num]
                dt_str = parse_vietnamese_date(fn_text)
                if dt_str:
                    extracted_dates.append(dt_str)

    if extracted_dates:
        best_date = max(extracted_dates)
    else:
        best_date = fallback_date

    clean_text = re.sub(r"\[\d+\]", "", text).strip()
    clean_text = re.sub(r"\s+", " ", clean_text)
    clean_text = re.sub(r" \.", ".", clean_text)

    return best_date, clean_text


def apply_article_date_overrides(
    doc_id: str,
    article_num: int,
    effective_date: Optional[str],
    expiration_date: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """
    Áp dụng quy định ghi đè mốc thời gian (effective_date / expiration_date) đặc thù cho từng Điều:
    - Luật Thuế TNCN 2007 (L_04_2007_QH12): Điều 10, 11, 19, 20, 21, 22 -> expiration_date = "2026-01-01"
    - Luật Thuế TNCN 2025 (L_109_2025_QH15): Điều 7, 8, 9, 10, 11 -> effective_date = "2026-01-01"
    - Luật Quản lý thuế 2019 (L_38_2019_QH14): Điều 51 -> expiration_date = "2026-01-01"
    - Luật Quản lý thuế 2025 (L_108_2025_QH15): Điều 13, 26 -> effective_date = "2026-01-01"
    """
    if doc_id == "L_04_2007_QH12" and article_num in (10, 11, 19, 20, 21, 22):
        expiration_date = "2026-01-01"
    elif doc_id == "L_109_2025_QH15" and article_num in (7, 8, 9, 10, 11):
        effective_date = "2026-01-01"
    elif doc_id == "L_38_2019_QH14" and article_num == 51:
        expiration_date = "2026-01-01"
    elif doc_id == "L_108_2025_QH15" and article_num in (13, 26):
        effective_date = "2026-01-01"

    return effective_date, expiration_date


def get_full_subpoint_text(sp: Dict[str, Any]) -> str:
    """Gom toàn bộ văn bản của Phân điểm bao gồm các Phân điểm cấp 2 bên trong."""
    lines = [f"Phân điểm {sp['label']}) {sp['content']}"]
    for ssp in sp.get("subsubpoints", []):
        lines.append(f"{ssp['label']}) {ssp['content']}")
    return "\n".join(lines)


def get_full_point_text(pt: Dict[str, Any]) -> str:
    """Gom toàn bộ văn bản của Điểm bao gồm tất cả các Phân điểm bên trong."""
    lines = [f"Điểm {pt['label']}) {pt['content']}"]
    for sp in pt.get("subpoints", []):
        lines.append(get_full_subpoint_text(sp))
    return "\n".join(lines)


def get_full_clause_text(cls: Dict[str, Any]) -> str:
    """Gom toàn bộ văn bản của Khoản bao gồm tất cả các Điểm, Phân điểm bên trong."""
    lines = [f"Khoản {cls['number']}. {cls['content']}"]
    for pt in cls.get("points", []):
        lines.append(get_full_point_text(pt))
    return "\n".join(lines)


def get_full_article_text(art: Dict[str, Any]) -> str:
    """Gom toàn bộ văn bản của Điều bao gồm tất cả các Khoản, Điểm, Phân điểm bên trong."""
    lines = []
    if "title" in art and art["title"]:
        lines.append(f"Điều {art['number']}. {art['title']}")
    if "content" in art and art["content"]:
        lines.append(art["content"])

    for cls in art.get("clauses", []):
        lines.append(get_full_clause_text(cls))

    for pt in art.get("points", []):
        lines.append(get_full_point_text(pt))

    return "\n".join(lines)


def has_grandchild_points(art: Dict[str, Any]) -> bool:
    """Kiểm tra Điều có cấp cháu (points) nằm trong các clauses hay không."""
    for cls in art.get("clauses", []):
        if "points" in cls and len(cls["points"]) > 0:
            return True
    return False


def clause_has_grandchild(cls: Dict[str, Any]) -> bool:
    """Kiểm tra Khoản có cấp cháu (subpoints) nằm trong các points hay không."""
    for pt in cls.get("points", []):
        if "subpoints" in pt and len(pt["subpoints"]) > 0:
            return True
    return False


def point_has_grandchild(pt: Dict[str, Any]) -> bool:
    """Kiểm tra Điểm có cấp cháu (subsubpoints) nằm trong các subpoints hay không."""
    for sp in pt.get("subpoints", []):
        if "subsubpoints" in sp and len(sp["subsubpoints"]) > 0:
            return True
    return False


class LegalChunker:
    """Class chia chunk dữ liệu văn bản pháp luật theo BGE-M3 Tokenizer."""

    def __init__(
        self, model_name: str = "BAAI/bge-m3", max_chunk_tokens: int = 1024
    ) -> None:
        """
        Khởi tạo chunker.

        Args:
            model_name: Tên mô hình tokenizer (mặc định BAAI/bge-m3).
            max_chunk_tokens: Giới hạn token tối đa cho 1 chunk (mặc định 1024).
        """
        self.max_chunk_tokens = max_chunk_tokens
        print(f"Đang tải tokenizer {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("✓ Tải tokenizer thành công!\n")

    def count_tokens(self, text: str) -> int:
        """Đếm số token theo từ điển BGE-M3."""
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _build_context_text(
        self,
        doc_title: str,
        ch: Optional[Dict[str, Any]] = None,
        sec: Optional[Dict[str, Any]] = None,
        art: Optional[Dict[str, Any]] = None,
        cls: Optional[Dict[str, Any]] = None,
        pt: Optional[Dict[str, Any]] = None,
        sp: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Tạo chuỗi văn bản giàu ngữ cảnh (breadcrumb) từ Tiêu đề VB -> Chương -> Mục -> Điều -> Khoản -> Điểm -> Phân điểm.
        Tự động gom đầy đủ văn bản của tất cả các cấp con bên dưới nếu cấp hiện tại không bị phân tách.
        """
        parts = []

        if doc_title:
            parts.append(doc_title)

        if ch:
            parts.append(f"Chương {ch['number']}. {ch['title']}")

        if sec:
            parts.append(f"Mục {sec['number']}. {sec['title']}")

        if sp:
            if art:
                parts.append(f"Điều {art['number']}. {art['title']}")
                if "content" in art and art["content"]:
                    parts.append(art["content"])
            if cls:
                parts.append(f"Khoản {cls['number']}. {cls['content']}")
            if pt:
                parts.append(f"Điểm {pt['label']}) {pt['content']}")
            parts.append(get_full_subpoint_text(sp))
        elif pt:
            if art:
                parts.append(f"Điều {art['number']}. {art['title']}")
                if "content" in art and art["content"]:
                    parts.append(art["content"])
            if cls:
                parts.append(f"Khoản {cls['number']}. {cls['content']}")
            parts.append(get_full_point_text(pt))
        elif cls:
            if art:
                parts.append(f"Điều {art['number']}. {art['title']}")
                if "content" in art and art["content"]:
                    parts.append(art["content"])
            parts.append(get_full_clause_text(cls))
        elif art:
            parts.append(get_full_article_text(art))

        return "\n".join(parts)

    def create_chunks_from_document(
        self, doc_data: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Phân tách dữ liệu cấu trúc của 1 văn bản thành danh sách Chunks.

        Args:
            doc_data: Dictionary dữ liệu JSON cấu trúc của văn bản.

        Returns:
            Danh sách các Chunks đã được định dạng.
        """
        doc_id = doc_data.get("doc_id", "UNKNOWN")
        official_number = doc_data.get("official_number", "")
        doc_title = doc_data.get("title") or doc_data.get("document_title", "")
        fallback_effective_date = doc_data.get("effective_date")
        expiration_date = doc_data.get("expiration_date")
        footnotes = doc_data.get("footnotes", [])

        chunks: List[Dict[str, Any]] = []

        articles_with_context: List[
            Tuple[Optional[Dict], Optional[Dict], Dict[str, Any]]
        ] = []

        if "chapters" in doc_data:
            for ch in doc_data["chapters"]:
                has_articles_in_ch = False
                if "sections" in ch:
                    for sec in ch["sections"]:
                        sec_arts = sec.get("articles", [])
                        if sec_arts:
                            has_articles_in_ch = True
                            for art in sec_arts:
                                articles_with_context.append((ch, sec, art))
                elif "articles" in ch:
                    ch_arts = ch.get("articles", [])
                    if ch_arts:
                        has_articles_in_ch = True
                        for art in ch_arts:
                            articles_with_context.append((ch, None, art))

                if not has_articles_in_ch:
                    ch_text_raw = f"{doc_title}\nChương {ch['number']}. {ch['title']}"
                    ch_eff_date, ch_text_clean = extract_footnote_effective_date(
                        ch_text_raw, footnotes, fallback_effective_date
                    )
                    chunks.append(
                        {
                            "chunk_id": f"{doc_id}_Ch{ch['number']}",
                            "doc_id": doc_id,
                            "official_number": official_number,
                            "levels": {"chapter": ch["number"]},
                            "text": ch_text_clean,
                            "tokens": self.count_tokens(ch_text_clean),
                            "effective_date": ch_eff_date,
                            "expiration_date": expiration_date,
                        }
                    )

        if "articles" in doc_data:
            for art in doc_data["articles"]:
                articles_with_context.append((None, None, art))

        # Phân tách từng Điều theo quy tắc Subdivision Rule
        for ch, sec, art in articles_with_context:
            art_num = art["number"]
            art_text_raw = self._build_context_text(doc_title, ch, sec, art)
            art_eff_date, art_text_clean = extract_footnote_effective_date(
                art_text_raw, footnotes, fallback_effective_date
            )
            art_tokens = self.count_tokens(art_text_clean)

            eff_date, exp_date = apply_article_date_overrides(
                doc_id, art_num, art_eff_date, expiration_date
            )

            if art_tokens <= self.max_chunk_tokens or not has_grandchild_points(art):
                chunk_obj = {
                    "chunk_id": f"{doc_id}_A{art_num}",
                    "doc_id": doc_id,
                    "official_number": official_number,
                    "levels": {"article": art_num},
                    "text": art_text_clean,
                    "tokens": art_tokens,
                    "effective_date": eff_date,
                    "expiration_date": exp_date,
                }
                chunks.append(chunk_obj)
            else:
                self._process_clauses(
                    doc_id,
                    official_number,
                    doc_title,
                    fallback_effective_date,
                    expiration_date,
                    footnotes,
                    ch,
                    sec,
                    art,
                    chunks,
                )

        return chunks

    def _process_clauses(
        self,
        doc_id: str,
        official_number: str,
        doc_title: str,
        fallback_effective_date: Optional[str],
        expiration_date: Optional[str],
        footnotes: List[Dict[str, Any]],
        ch: Optional[Dict[str, Any]],
        sec: Optional[Dict[str, Any]],
        art: Dict[str, Any],
        chunks: List[Dict[str, Any]],
    ) -> None:
        """Xử lý hạ cấp xuống Khoản khi Điều vượt 512 tokens."""
        art_num = art["number"]
        clauses = art.get("clauses", [])

        if not clauses:
            art_text_raw = self._build_context_text(doc_title, ch, sec, art)
            art_eff_date, art_text_clean = extract_footnote_effective_date(
                art_text_raw, footnotes, fallback_effective_date
            )
            eff_date, exp_date = apply_article_date_overrides(
                doc_id, art_num, art_eff_date, expiration_date
            )
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_A{art_num}",
                    "doc_id": doc_id,
                    "official_number": official_number,
                    "levels": {"article": art_num},
                    "text": art_text_clean,
                    "tokens": self.count_tokens(art_text_clean),
                    "effective_date": eff_date,
                    "expiration_date": exp_date,
                }
            )
            return

        for cls in clauses:
            cls_num = cls["number"]
            cls_text_raw = self._build_context_text(doc_title, ch, sec, art, cls)
            cls_eff_date, cls_text_clean = extract_footnote_effective_date(
                cls_text_raw, footnotes, fallback_effective_date
            )
            cls_tokens = self.count_tokens(cls_text_clean)

            eff_date, exp_date = apply_article_date_overrides(
                doc_id, art_num, cls_eff_date, expiration_date
            )

            if cls_tokens <= self.max_chunk_tokens or not clause_has_grandchild(cls):
                chunk_obj = {
                    "chunk_id": f"{doc_id}_A{art_num}_C{cls_num}",
                    "doc_id": doc_id,
                    "official_number": official_number,
                    "levels": {"article": art_num, "clause": cls_num},
                    "text": cls_text_clean,
                    "tokens": cls_tokens,
                    "effective_date": eff_date,
                    "expiration_date": exp_date,
                }
                chunks.append(chunk_obj)
            else:
                self._process_points(
                    doc_id,
                    official_number,
                    doc_title,
                    fallback_effective_date,
                    expiration_date,
                    footnotes,
                    ch,
                    sec,
                    art,
                    cls,
                    chunks,
                )

    def _process_points(
        self,
        doc_id: str,
        official_number: str,
        doc_title: str,
        fallback_effective_date: Optional[str],
        expiration_date: Optional[str],
        footnotes: List[Dict[str, Any]],
        ch: Optional[Dict[str, Any]],
        sec: Optional[Dict[str, Any]],
        art: Dict[str, Any],
        cls: Dict[str, Any],
        chunks: List[Dict[str, Any]],
    ) -> None:
        """Xử lý hạ cấp xuống Điểm khi Khoản vượt 512 tokens."""
        art_num = art["number"]
        cls_num = cls["number"]
        points = cls.get("points", [])

        if not points:
            cls_text_raw = self._build_context_text(doc_title, ch, sec, art, cls)
            cls_eff_date, cls_text_clean = extract_footnote_effective_date(
                cls_text_raw, footnotes, fallback_effective_date
            )
            eff_date, exp_date = apply_article_date_overrides(
                doc_id, art_num, cls_eff_date, expiration_date
            )
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_A{art_num}_C{cls_num}",
                    "doc_id": doc_id,
                    "official_number": official_number,
                    "levels": {"article": art_num, "clause": cls_num},
                    "text": cls_text_clean,
                    "tokens": self.count_tokens(cls_text_clean),
                    "effective_date": eff_date,
                    "expiration_date": exp_date,
                }
            )
            return

        for pt in points:
            pt_label = pt["label"]
            pt_text_raw = self._build_context_text(doc_title, ch, sec, art, cls, pt)
            pt_eff_date, pt_text_clean = extract_footnote_effective_date(
                pt_text_raw, footnotes, fallback_effective_date
            )
            pt_tokens = self.count_tokens(pt_text_clean)

            eff_date, exp_date = apply_article_date_overrides(
                doc_id, art_num, pt_eff_date, expiration_date
            )

            if pt_tokens <= self.max_chunk_tokens or "subpoints" not in pt:
                chunk_obj = {
                    "chunk_id": f"{doc_id}_A{art_num}_C{cls_num}_P{pt_label}",
                    "doc_id": doc_id,
                    "official_number": official_number,
                    "levels": {
                        "article": art_num,
                        "clause": cls_num,
                        "point": pt_label,
                    },
                    "text": pt_text_clean,
                    "tokens": pt_tokens,
                    "effective_date": eff_date,
                    "expiration_date": exp_date,
                }
                chunks.append(chunk_obj)
            else:
                for sp in pt.get("subpoints", []):
                    sp_label = sp["label"]
                    sp_text_raw = self._build_context_text(
                        doc_title, ch, sec, art, cls, pt, sp
                    )
                    sp_eff_date, sp_text_clean = extract_footnote_effective_date(
                        sp_text_raw, footnotes, fallback_effective_date
                    )
                    sp_tokens = self.count_tokens(sp_text_clean)

                    sp_eff_date_final, sp_exp_date_final = (
                        apply_article_date_overrides(
                            doc_id, art_num, sp_eff_date, expiration_date
                        )
                    )

                    chunk_obj = {
                        "chunk_id": f"{doc_id}_A{art_num}_C{cls_num}_P{pt_label}_SP{sp_label}",
                        "doc_id": doc_id,
                        "official_number": official_number,
                        "levels": {
                            "article": art_num,
                            "clause": cls_num,
                            "point": pt_label,
                            "subpoint": sp_label,
                        },
                        "text": sp_text_clean,
                        "tokens": sp_tokens,
                        "effective_date": sp_eff_date_final,
                        "expiration_date": sp_exp_date_final,
                    }
                    chunks.append(chunk_obj)


def process_all_structured_files(base_dir: Optional[str] = None) -> None:
    """
    Quét tất cả các file JSON cấu trúc trong data/processed/structured/
    và xuất kết quả các Chunks tương ứng ra data/processed/chunks/ dạng .jsonl.
    """
    if not base_dir:
        base_dir = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    structured_dir = os.path.join(base_dir, "data", "processed", "structured")
    chunks_dir = os.path.join(base_dir, "data", "processed", "chunks")

    if not os.path.exists(structured_dir):
        print(f"Thư mục không tồn tại: {structured_dir}")
        return

    json_files: List[Tuple[str, str]] = []
    for root, _, files in os.walk(structured_dir):
        for f in files:
            if f.endswith(".json") and not f.startswith("."):
                full_input = os.path.join(root, f)
                rel_path = os.path.relpath(full_input, structured_dir)
                rel_jsonl_path = os.path.splitext(rel_path)[0] + ".jsonl"
                full_output = os.path.join(chunks_dir, rel_jsonl_path)
                json_files.append((full_input, full_output))

    if not json_files:
        print(f"Không tìm thấy file JSON nào trong {structured_dir}")
        return

    print(f"Tìm thấy {len(json_files)} file JSON cấu trúc. Bắt đầu chia chunks...\n")
    chunker = LegalChunker(model_name="BAAI/bge-m3", max_chunk_tokens=1024)

    total_chunks = 0

    for input_json_path, output_jsonl_path in sorted(json_files):
        try:
            with open(input_json_path, "r", encoding="utf-8") as f:
                doc_data = json.load(f)

            doc_chunks = chunker.create_chunks_from_document(doc_data)
            total_chunks += len(doc_chunks)

            os.makedirs(os.path.dirname(output_jsonl_path), exist_ok=True)
            with open(output_jsonl_path, "w", encoding="utf-8") as f:
                for chk in doc_chunks:
                    f.write(json.dumps(chk, ensure_ascii=False) + "\n")

            print(
                f"✓ Đã xuất {len(doc_chunks)} chunks -> {os.path.relpath(output_jsonl_path, base_dir)}"
            )
        except Exception as e:
            print(f"❌ Lỗi khi chia chunk file {os.path.basename(input_json_path)}: {e}")

    print(f"\n🎉 Hoàn thành! Tổng cộng xuất ra {total_chunks} Chunks trong 19 file JSONL!")
