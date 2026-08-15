"""
Module parser: Phân tích cú pháp và bóc tách văn bản sạch (.txt) sang dữ liệu có cấu trúc (JSON).

Thực hiện:
- Đọc catalog từ data/catalog/documents.json để lấy đường dẫn file .txt đầu vào (trường file_paths.text).
- Phân tích và trích xuất cây cấu trúc: Chương -> Mục -> Điều -> Khoản -> Điểm -> Phân điểm -> Phân điểm cấp 2.
- Trích xuất toàn bộ chú thích Footnotes [1], [2] ở đầu dòng vào trường 'footnotes' độc lập ở cấp gốc.
- Nếu một đoạn văn bản nằm trong cặp ngoặc kép "..." (kể cả chứa các chuỗi giống số khoản hay điểm),
  toàn bộ đoạn ngoặc kép đó sẽ thuộc về content của phần tử hiện tại.
- GắnMetadata từ catalog lên đầu file JSON (bỏ qua các trường quan hệ), sau đó tới các trường cấu trúc và footnotes.
- Xuất kết quả ra file JSON tương ứng tại data/processed/structured/<Thể_loại>/<Tên_file>.json.
"""

import json
import os
import re
import unicodedata
from typing import Dict, Any, List, Optional, Tuple


def is_chapter(line: str) -> Optional[Dict[str, Any]]:
    """
    Nhận diện dòng tiêu đề Chương.
    Ví dụ: 'Chương I. NHỮNG QUY ĐỊNH CHUNG', 'Chương II. CĂN CỨ TÍNH THUẾ'
    """
    line_clean = line.strip()
    match = re.match(
        r"^Chương\s+([0-9]+|[IVXLCDMivxlcdm]+)[\.\s:\-–]*(.*)$",
        line_clean,
        re.IGNORECASE,
    )
    if match:
        num = match.group(1).upper()
        title = match.group(2).strip()
        return {"number": num, "title": title}
    return None


def is_section(line: str) -> Optional[Dict[str, Any]]:
    """
    Nhận diện dòng tiêu đề Mục.
    Ví dụ: 'Mục 1. TIÊU ĐỀ MỤC', 'Mục 2. ĐỐI TƯỢNG BỊ XỬ PHẠT'
    """
    line_clean = line.strip()
    match = re.match(
        r"^Mục\s+([0-9]+|[IVXLCDMivxlcdm]+)[\.\s:\-–]*(.*)$",
        line_clean,
        re.IGNORECASE,
    )
    if match:
        raw_num = match.group(1)
        title = match.group(2).strip()
        num = int(raw_num) if raw_num.isdigit() else raw_num.upper()
        return {"number": num, "title": title}
    return None


def is_article(line: str) -> Optional[Dict[str, Any]]:
    """
    Nhận diện dòng tiêu đề Điều.
    Ví dụ: 'Điều 1. Phạm vi điều chỉnh', 'Điều 9.[2] Các khoản giảm trừ'
    """
    line_clean = line.strip()
    match = re.match(
        r"^Điều\s+(\d+)(?:\[\d+\])?[\.\s:\-–]*(.*)$",
        line_clean,
        re.IGNORECASE,
    )
    if match:
        num = int(match.group(1))
        title = match.group(2).strip()
        return {"number": num, "title": title}
    return None


def is_clause(line: str) -> Optional[Dict[str, Any]]:
    """
    Nhận diện dòng đầu Khoản.
    Ví dụ: '1. Đối tượng nộp thuế...', '2.[3] Thu nhập từ tiền lương...'
    Lưu ý: Không nhận diện nếu dòng bắt đầu bằng dấu ngoặc kép '"' hoặc '“'.
    """
    line_clean = line.strip()
    if line_clean.startswith('"') or line_clean.startswith('“'):
        return None

    match = re.match(
        r"^(\d+)(?:\[\d+\])?[\.\s]+(.*)$",
        line_clean,
    )
    if match:
        num = int(match.group(1))
        content = match.group(2).strip()
        return {"number": num, "content": content}
    return None


def is_subsubpoint(line: str) -> Optional[Dict[str, Any]]:
    """
    Nhận diện dòng Điểm phụ cấp 2 (subsubpoint).
    Ví dụ: 'b.2.1) Trợ cấp cho đối tượng...', 'a.1.2) Nội dung...'
    """
    line_clean = line.strip()
    if line_clean.startswith('"') or line_clean.startswith('“'):
        return None

    match = re.match(
        r"^([a-zđ]\.\d+\.\d+)\)\s*(.*)$",
        line_clean,
        re.IGNORECASE,
    )
    if match:
        label = match.group(1).lower()
        content = match.group(2).strip()
        return {"label": label, "content": content}
    return None


def is_subpoint(line: str) -> Optional[Dict[str, Any]]:
    """
    Nhận diện dòng Phân điểm / Điểm phụ (subpoint).
    Ví dụ: 'b.1) Trợ cấp...', 'b.5) Phụ cấp thu hút...'
    """
    line_clean = line.strip()
    if line_clean.startswith('"') or line_clean.startswith('“'):
        return None

    match = re.match(
        r"^([a-zđ]\.\d+)\)\s*(.*)$",
        line_clean,
        re.IGNORECASE,
    )
    if match:
        label = match.group(1).lower()
        content = match.group(2).strip()
        return {"label": label, "content": content}
    return None


def is_point(line: str) -> Optional[Dict[str, Any]]:
    """
    Nhận diện dòng Điểm (point).
    Ví dụ: 'a) Thu nhập từ...', 'b) Tiền lương...'
    """
    line_clean = line.strip()
    if line_clean.startswith('"') or line_clean.startswith('“'):
        return None

    match = re.match(
        r"^([a-zđ])\)\s*(.*)$",
        line_clean,
        re.IGNORECASE,
    )
    if match:
        label = match.group(1).lower()
        content = match.group(2).strip()
        return {"label": label, "content": content}
    return None


def is_footnote(line: str) -> Optional[Dict[str, Any]]:
    """
    Nhận diện dòng chú thích Footnote ở đầu dòng.
    Ví dụ: '[1] Luật này có hiệu lực...', '[2] Được sửa đổi bởi...'
    """
    line_clean = line.strip()
    match = re.match(
        r"^\[(\d+)\]\s*(.*)$",
        line_clean,
    )
    if match:
        num = int(match.group(1))
        text = match.group(2).strip()
        return {"number": num, "text": text}
    return None


def has_unclosed_quote(text: str, in_quote: bool = False) -> bool:
    """
    Theo dõi và kiểm tra trạng thái mở/đóng ngoặc kép qua chuỗi văn bản.
    Hỗ trợ ngoặc kép cong “ ” và ngoặc kép thẳng ".
    """
    state = in_quote
    for char in text:
        if char == "“":
            state = True
        elif char == "”":
            state = False
        elif char == '"':
            state = not state
    return state


def parse_content_quoted(lines: List[str], start_idx: int) -> Tuple[str, int]:
    """
    Duyệt và gom các dòng văn bản nội dung.
    Nếu phát hiện mở ngoặc kép mà chưa đóng, tiếp tục đọc gom dòng cho đến khi đóng ngoặc kép.

    Args:
        lines: Danh sách tất cả các dòng của file.
        start_idx: Chỉ số dòng bắt đầu đọc.

    Returns:
        Tuple chứa (chuỗi_nội_dung_đã_gom, chỉ_số_dòng_tiếp_theo)
    """
    collected = [lines[start_idx].strip()]
    curr = start_idx
    n = len(lines)

    in_quote = has_unclosed_quote(lines[start_idx])

    if in_quote:
        curr += 1
        while curr < n:
            line = lines[curr].strip()
            if not line:
                curr += 1
                continue

            collected.append(line)
            in_quote = has_unclosed_quote(line, in_quote)
            curr += 1

            if not in_quote:
                break
        return " ".join(collected), curr

    return collected[0], start_idx + 1


class LegalParser:
    """Class xử lý phân tích và bóc tách cấu trúc văn bản pháp luật."""

    def __init__(self) -> None:
        pass

    def parse_file(self, input_txt_path: str) -> Dict[str, Any]:
        """
        Phân tích cú pháp một file .txt và dựng cây phân cấp JSON động.

        Args:
            input_txt_path: Đường dẫn file .txt cần phân tích.

        Returns:
            Dict cấu trúc cây văn bản pháp luật.
        """
        with open(input_txt_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]

        document_title = ""
        preamble_lines: List[str] = []
        footnotes: List[Dict[str, Any]] = []

        raw_chapters: List[Dict[str, Any]] = []
        standalone_articles: List[Dict[str, Any]] = []

        curr_chapter: Optional[Dict[str, Any]] = None
        curr_section: Optional[Dict[str, Any]] = None
        curr_article: Optional[Dict[str, Any]] = None
        curr_clause: Optional[Dict[str, Any]] = None
        curr_point: Optional[Dict[str, Any]] = None
        curr_subpoint: Optional[Dict[str, Any]] = None

        in_footnote_section = False
        curr_footnote_item: Optional[Dict[str, Any]] = None

        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]
            if not line:
                i += 1
                continue

            # 1. Footnotes ở cuối văn bản (khi gặp [n] ở đầu dòng thì toàn bộ đoạn sau thuộc Footnotes)
            fn = is_footnote(line)
            if fn or in_footnote_section:
                in_footnote_section = True
                if fn:
                    curr_footnote_item = {"number": fn["number"], "text": fn["text"]}
                    footnotes.append(curr_footnote_item)
                elif curr_footnote_item is not None:
                    curr_footnote_item["text"] += " " + line
                i += 1
                continue

            # 2. Chương
            ch = is_chapter(line)
            if ch:
                curr_chapter = {
                    "number": ch["number"],
                    "title": ch["title"],
                    "sections": [],
                    "articles": [],
                }
                raw_chapters.append(curr_chapter)
                curr_section = None
                curr_article = None
                curr_clause = None
                curr_point = None
                curr_subpoint = None
                i += 1
                continue

            # 3. Mục
            sec = is_section(line)
            if sec:
                curr_section = {
                    "number": sec["number"],
                    "title": sec["title"],
                    "articles": [],
                }
                if curr_chapter:
                    curr_chapter["sections"].append(curr_section)
                curr_article = None
                curr_clause = None
                curr_point = None
                curr_subpoint = None
                i += 1
                continue

            # 4. Điều
            art = is_article(line)
            if art:
                curr_article = {
                    "number": art["number"],
                    "title": art["title"],
                    "clauses": [],
                }
                if curr_section:
                    curr_section["articles"].append(curr_article)
                elif curr_chapter:
                    curr_chapter["articles"].append(curr_article)
                else:
                    standalone_articles.append(curr_article)

                curr_clause = None
                curr_point = None
                curr_subpoint = None
                i += 1
                continue

            # 5. Khoản (Chỉ nhận diện nếu không bắt đầu bằng dấu ngoặc kép)
            cls = is_clause(line)
            if cls and curr_article is not None:
                content, next_idx = parse_content_quoted(lines, i)
                cls_content = re.sub(r"^\d+(?:\[\d+\])?[\.\s]+", "", content).strip()

                curr_clause = {
                    "number": cls["number"],
                    "content": cls_content,
                    "points": [],
                }
                curr_article["clauses"].append(curr_clause)
                curr_point = None
                curr_subpoint = None
                i = next_idx
                continue

            # 6. Điểm phụ cấp 2 (subsubpoint)
            ssp = is_subsubpoint(line)
            if ssp and curr_subpoint is not None:
                content, next_idx = parse_content_quoted(lines, i)
                ssp_content = re.sub(r"^[a-zđ]\.\d+\.\d+\)\s*", "", content, flags=re.IGNORECASE).strip()

                subsubpoint_item = {
                    "label": ssp["label"],
                    "content": ssp_content,
                }
                if "subsubpoints" not in curr_subpoint:
                    curr_subpoint["subsubpoints"] = []
                curr_subpoint["subsubpoints"].append(subsubpoint_item)

                i = next_idx
                continue

            # 7. Phân điểm / Điểm phụ (subpoint)
            sp = is_subpoint(line)
            if sp and curr_point is not None:
                content, next_idx = parse_content_quoted(lines, i)
                sp_content = re.sub(r"^[a-zđ]\.\d+\)\s*", "", content, flags=re.IGNORECASE).strip()

                curr_subpoint = {
                    "label": sp["label"],
                    "content": sp_content,
                }
                if "subpoints" not in curr_point:
                    curr_point["subpoints"] = []
                curr_point["subpoints"].append(curr_subpoint)

                i = next_idx
                continue

            # 8. Điểm (point)
            pt = is_point(line)
            if pt and (curr_clause is not None or curr_article is not None):
                content, next_idx = parse_content_quoted(lines, i)
                pt_content = re.sub(r"^[a-zđ]\)\s*", "", content, flags=re.IGNORECASE).strip()

                curr_point = {
                    "label": pt["label"],
                    "content": pt_content,
                }
                if curr_clause is not None:
                    curr_clause["points"].append(curr_point)
                else:
                    if "points" not in curr_article:
                        curr_article["points"] = []
                    curr_article["points"].append(curr_point)

                curr_subpoint = None
                i = next_idx
                continue

            # 9. Nội dung thuộc Content cấp hiện tại (bỏ qua các dòng preamble ở đầu văn bản)
            content, next_idx = parse_content_quoted(lines, i)
            if not curr_chapter and not curr_article:
                pass
            elif curr_clause is not None:
                if not curr_clause["content"]:
                    curr_clause["content"] = content
                else:
                    curr_clause["content"] += " " + content
            elif curr_article is not None:
                if "content" not in curr_article:
                    curr_article["content"] = content
                else:
                    curr_article["content"] += " " + content

            i = next_idx

        # Dọn dẹp cây dữ liệu (xoá các mảng rỗng để có cây cấu trúc linh hoạt)
        final_doc: Dict[str, Any] = {}

        cleaned_chapters = []
        for ch in raw_chapters:
            if "sections" in ch and not ch["sections"]:
                del ch["sections"]
            if "sections" in ch:
                for sec in ch["sections"]:
                    if "articles" in sec:
                        for art in sec["articles"]:
                            self._clean_article(art)
            if "articles" in ch and not ch["articles"]:
                del ch["articles"]
            if "articles" in ch:
                for art in ch["articles"]:
                    self._clean_article(art)
            cleaned_chapters.append(ch)

        if standalone_articles:
            for art in standalone_articles:
                self._clean_article(art)
            final_doc["articles"] = standalone_articles

        if cleaned_chapters:
            final_doc["chapters"] = cleaned_chapters

        if footnotes:
            final_doc["footnotes"] = footnotes

        return final_doc

    def _clean_article(self, art: Dict[str, Any]) -> None:
        """Dọn dẹp mảng rỗng thừa trong đối tượng Điều."""
        if "clauses" in art and not art["clauses"]:
            del art["clauses"]
        if "clauses" in art:
            for cls in art["clauses"]:
                if "points" in cls and not cls["points"]:
                    del cls["points"]
                if "points" in cls:
                    for pt in cls["points"]:
                        if "subpoints" in pt and not pt["subpoints"]:
                            del pt["subpoints"]
                        if "subpoints" in pt:
                            for sp in pt["subpoints"]:
                                if "subsubpoints" in sp and not sp["subsubpoints"]:
                                    del sp["subsubpoints"]

    def save_structured_json(self, data: Dict[str, Any], output_json_path: str) -> None:
        """Lưu dữ liệu cấu trúc ra file JSON với chuẩn UTF-8."""
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✓ Đã xuất JSON cấu trúc: {output_json_path}")


def process_all_catalog_documents(base_dir: Optional[str] = None) -> None:
    """
    Duyệt catalog từ data/catalog/documents.json, lấy đường dẫn file_paths.text
    và parse tương ứng sang data/processed/structured/<Thể_loại>/<Tên_file>.json.
    """
    if not base_dir:
        base_dir = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    catalog_path = os.path.join(base_dir, "data", "catalog", "documents.json")

    if not os.path.exists(catalog_path):
        print(f"Không tìm thấy file catalog: {catalog_path}")
        return

    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    parser = LegalParser()
    print(f"Bắt đầu parse {len(catalog)} văn bản từ catalog/documents.json...\n")

    for entry in catalog:
        txt_rel_path = entry.get("file_paths", {}).get("text", "")
        if not txt_rel_path:
            continue

        txt_full_path = os.path.join(base_dir, txt_rel_path)
        if not os.path.exists(txt_full_path):
            print(f"⚠️ Không tìm thấy file text: {txt_full_path}")
            continue

        json_rel_path = txt_rel_path.replace("data/processed/text/", "data/processed/structured/").replace(".txt", ".json")
        json_full_path = os.path.join(base_dir, json_rel_path)

        try:
            parsed_data = parser.parse_file(txt_full_path)

            # 1. Gắn thông tin catalog lên đầu (bỏ qua các trường quan hệ & file_paths)
            relationship_keys = {"guided_by", "implemented_by", "amended_by", "replaced_by", "file_paths"}
            final_json = {}
            for k, v in entry.items():
                if k not in relationship_keys:
                    final_json[k] = v

            # 2. Gắn thông tin cấu trúc (preamble, chapters, articles) và footnotes theo sau
            for k, v in parsed_data.items():
                if k != "document_title":
                    final_json[k] = v

            parser.save_structured_json(final_json, json_full_path)
        except Exception as e:
            print(f"❌ Lỗi khi parse file {txt_rel_path}: {e}")

    print("\n🎉 Hoàn thành parse tất cả văn bản sang JSON cấu trúc!")
