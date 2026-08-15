"""
Module relation_extractor: Xây dựng mối quan hệ pháp lý giữa các văn bản và điều khoản.

Thực hiện:
- Nạp danh mục văn bản và mối quan hệ từ data/catalog/documents.json.
- Đọc từng chunk trong data/processed/chunks/.
- Loại bỏ các đoạn văn bản trong cặp dấu ngoặc kép ("...", “...”) để tránh nhận diện nhầm.
- Nhận diện các viện dẫn/trích dẫn pháp lý nội bộ và liên văn bản bằng bộ Regex quy tắc (PEP-8 compliant).
- Giữ điểm ở dạng chữ cái điểm lõi (a.1 -> a), không tách tiểu điểm.
- Nạp tập tất cả các chunk_id thực tế và tự động đối chiếu để gán target_id chuẩn xác 100%:
    + Bóc tách A152_C1 nhưng dữ liệu chỉ có A152 -> Rơi về A152.
    + Bóc tách A152 nhưng Điều 152 bị chẻ thành A152_C1, A152_C2, A152_C3 -> Gán tất cả các chunk con A152_*.
- Xuất kết quả ra file data/processed/relations/references.jsonl.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple


def load_document_relations(
    catalog_path: str,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Set[str]]]:
    """
    Nạp thông tin catalog và xây dựng bản đồ quan hệ giữa các văn bản pháp luật hai chiều (Bidirectional).

    Args:
        catalog_path: Đường dẫn tới file documents.json catalog.

    Returns:
        Tuple (doc_map, doc_relations):
            doc_map: Từ điển tra cứu theo doc_id.
            doc_relations: Từ điển ánh xạ doc_id sang tập các doc_id liên quan hai chiều.
    """
    if not os.path.exists(catalog_path):
        print(f"⚠️ Không tìm thấy file catalog tại: {catalog_path}")
        return {}, {}

    with open(catalog_path, "r", encoding="utf-8") as f:
        doc_list = json.load(f)

    doc_map: Dict[str, Dict[str, Any]] = {}
    doc_relations: Dict[str, Set[str]] = {}

    for item in doc_list:
        doc_id = item.get("doc_id")
        if not doc_id:
            continue
        doc_map[doc_id] = item
        if doc_id not in doc_relations:
            doc_relations[doc_id] = {doc_id}

    for item in doc_list:
        doc_id = item.get("doc_id")
        if not doc_id:
            continue

        for rel_field in ("guided_by", "implemented_by", "amended_by"):
            vals = item.get(rel_field, [])
            if isinstance(vals, list):
                for target in vals:
                    doc_relations[doc_id].add(target)
                    if target in doc_relations:
                        doc_relations[target].add(doc_id)

        rep = item.get("replaced_by")
        if rep:
            doc_relations[doc_id].add(rep)
            if rep in doc_relations:
                doc_relations[rep].add(doc_id)

    return doc_map, doc_relations


def load_all_existing_chunk_ids(chunks_dir: str) -> Set[str]:
    """
    Nạp toàn bộ danh sách các chunk_id thực tế đang tồn tại trong hệ thống từ data/processed/chunks/.

    Args:
        chunks_dir: Thư mục chứa các file chunks .jsonl.

    Returns:
        Tập tập hợp tất cả các chunk_id hợp lệ.
    """
    existing_ids: Set[str] = set()
    if not os.path.exists(chunks_dir):
        return existing_ids

    for root, _, files in os.walk(chunks_dir):
        for f in files:
            if f.endswith(".jsonl") and not f.startswith("."):
                file_path = os.path.join(root, f)
                with open(file_path, "r", encoding="utf-8") as f_in:
                    for line in f_in:
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line.strip())
                            cid = obj.get("chunk_id")
                            if cid:
                                existing_ids.add(cid)
                        except Exception:
                            pass
    return existing_ids


def match_target_to_existing_chunk_ids(
    candidate_target_id: str,
    existing_chunk_ids: Set[str],
) -> List[str]:
    """
    Đối chiếu candidate_target_id với tập các chunk_id thực tế:
    1. Nếu candidate_target_id có trong existing_chunk_ids -> trả về [candidate_target_id].
    2. Nếu candidate_target_id không có trong existing_chunk_ids:
       a. Tìm các chunk con trong existing_chunk_ids bắt đầu bằng candidate_target_id + "_"
          (ví dụ A152 -> tìm thấy A152_C1, A152_C2...). Nếu có -> trả về danh sách tất cả các chunk con.
       b. Nếu không có chunk con, lùi cấp cha (ví dụ A152_C1_Pa -> lùi về A152_C1 -> A152).
          Nếu cấp cha có trong existing_chunk_ids -> trả về [cấp cha].
    3. Nếu vẫn không khớp -> trả về giữ nguyên [candidate_target_id].

    Args:
        candidate_target_id: Mã target_id dự kiến bóc tách từ Regex.
        existing_chunk_ids: Tập tất cả mã chunk_id thực tế đang tồn tại.

    Returns:
        Danh sách các mã target_id hợp lệ đã đối chiếu.
    """
    if not existing_chunk_ids or candidate_target_id in existing_chunk_ids:
        return [candidate_target_id]

    # 2a. Tìm tất cả các chunk con bắt đầu bằng candidate_target_id + "_"
    prefix = f"{candidate_target_id}_"
    children = [cid for cid in sorted(existing_chunk_ids) if cid.startswith(prefix)]
    if children:
        return children

    # 2b. Lùi về các cấp cha trực tiếp (ví dụ A152_C1_Pa -> A152_C1 -> A152)
    # BẮT BỘC không được lùi quá số Điều (phải còn ít nhất doc_id và A<art>)
    parts = candidate_target_id.split("_")
    while len(parts) > 1:
        parts.pop()
        # Nếu phần bị cắt làm mất phần chứa "A<art>" -> dừng lùi ngay lập tức
        if not any(p.startswith("A") for p in parts):
            break
        parent_id = "_".join(parts)
        if parent_id in existing_chunk_ids:
            return [parent_id]
        parent_prefix = f"{parent_id}_"
        parent_children = [
            cid for cid in sorted(existing_chunk_ids) if cid.startswith(parent_prefix)
        ]
        if parent_children:
            return parent_children

    return [candidate_target_id]


def resolve_target_doc_id(
    evidence: str,
    source_doc_id: str,
    candidate_doc_ids: Optional[Set[str]] = None,
    doc_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[str]:
    """
    Tự động phân giải chính xác target_doc_id dựa trên cụm từ trích dẫn (evidence),
    tập candidate_doc_ids của văn bản nguồn, và catalog doc_map cho toàn bộ các văn bản.
    Nếu trích dẫn một văn bản ngoài không nằm trong catalog doc_map -> Trả về None để bỏ qua.
    """
    ev_lower = evidence.lower()
    doc_map_dict = doc_map or {}

    # 1. Ưu tiên kiểm tra các cụm dẫn chiếu nội bộ rõ ràng ("Luật này", "Nghị định này", "Thông tư này", "Điều này", "Khoản này", "Điểm này")
    if any(k in ev_lower for k in ["luật này", "nghị định này", "thông tư này", "nghị quyết này", "điều này", "khoản này", "điểm này"]):
        return source_doc_id

    # 2. Soi theo số hiệu official_number trong catalog (ví dụ "126/2020", "38/2019", "111/2013", "80/2021"...)
    for doc_id_key, info in doc_map_dict.items():
        off_num = str(info.get("official_number", "")).lower()
        if off_num and len(off_num) > 4:
            num_parts = off_num.split("/")
            if len(num_parts) >= 2:
                core_num = f"{num_parts[0]}/{num_parts[1]}"
                if core_num in ev_lower:
                    return doc_id_key

    # 3. Soi theo tên luật chính yếu (Luật Quản lý thuế / Luật Thuế TNCN)
    if "quản lý thuế" in ev_lower or "qlt" in ev_lower or "luật qu" in ev_lower:
        if "108/2025" in ev_lower or "108" in ev_lower:
            return "L_108_2025_QH15"
        if "38/2019" in ev_lower or "38" in ev_lower or "2019" in ev_lower:
            return "L_38_2019_QH14"
        return "L_38_2019_QH14" if "L_38_2019_QH14" in doc_map_dict else None

    if "thuế thu nhập cá nhân" in ev_lower or "tncn" in ev_lower:
        if "109/2025" in ev_lower or "109" in ev_lower:
            return "L_109_2025_QH15"
        if "04/2007" in ev_lower or "04" in ev_lower or "2007" in ev_lower:
            return "L_04_2007_QH12"
        return "L_04_2007_QH12" if "L_04_2007_QH12" in doc_map_dict else None

    # 4. Dẫn chiếu theo tên loại văn bản + số hiệu (ví dụ "nghị định 126", "thông tư 80", "nghị định 117"...)
    for doc_id_key, info in doc_map_dict.items():
        off_num = str(info.get("official_number", "")).lower()
        if off_num:
            num_match = re.search(r"(\d+)/\d+", off_num)
            if num_match:
                num_val = num_match.group(1)
                doc_type = str(info.get("doc_type", "")).lower()
                if doc_type and f"{doc_type} {num_val}" in ev_lower:
                    return doc_id_key

    # 5. Nếu câu trích dẫn nhắc tên một văn bản cụ thể (nghị định, thông tư, luật, quyết định,...) nhưng KHÔNG nằm trong doc_map catalog -> TRẢ VỀ None (bỏ qua)
    if any(k in ev_lower for k in ["nghị định", "thông tư", "luật", "quyết định", "nghị quyết", "pháp lệnh"]):
        return None

    # 6. Mặc định dẫn chiếu nội bộ nếu chỉ nêu "Điều X" hoặc "khoản Y Điều Z" mà không nhắc tới văn bản ngoài nào
    return source_doc_id


def is_self_target(chunk_id: str, target_id: str) -> bool:
    """
    Kiểm tra xem target_id có trùng với chính chunk_id hiện tại hay không.
    Tuyệt đối không cho phép một chunk tự dẫn chiếu / target tới chính bản thân nó.

    Args:
        chunk_id: Mã chunk nguồn hiện tại.
        target_id: Mã chunk đích dự kiến.

    Returns:
        True nếu trùng nhau (tự target chính mình), ngược lại False.
    """
    if not chunk_id or not target_id:
        return False
    return chunk_id.strip() == target_id.strip()


def build_target_id(
    target_doc_id: str,
    article: Optional[Any] = None,
    clause: Optional[Any] = None,
    point: Optional[Any] = None,
) -> Optional[str]:
    """
    Ghép các thành phần cấu trúc thô thành mã target_id chuẩn.
    Giữ cách bóc tách điểm cũ (a.1 -> a), không tách tiểu điểm.
    Ví dụ: điểm 'd.1' hoặc 'a.2' -> chỉ nhận điểm lõi 'd' hoặc 'a' -> '..._Pd'
    """
    if not target_doc_id:
        return None

    doc_clean = str(target_doc_id).strip()
    parts = [doc_clean]

    if article is not None and str(article).strip() and str(article).strip().lower() != "none":
        art_str = str(article).strip().upper()
        if art_str.startswith("A"):
            art_str = art_str[1:]
        parts.append(f"A{art_str}")

        if clause is not None and str(clause).strip() and str(clause).strip().lower() != "none":
            cls_str = str(clause).strip().upper()
            if cls_str.startswith("C"):
                cls_str = cls_str[1:]
            parts.append(f"C{cls_str}")

            if point is not None and str(point).strip() and str(point).strip().lower() != "none":
                pt_str = str(point).strip().lower()
                if pt_str.startswith("p"):
                    pt_str = pt_str[1:]
                pt_str = pt_str.replace("(", "").replace(")", "")
                # Điểm a.1 -> cắt chỉ nhận điểm lõi a (chữ cái đầu)
                if "." in pt_str:
                    pt_str = pt_str.split(".")[0]
                parts.append(f"P{pt_str}")

    return "_".join(parts)


def strip_quoted_text(text: str) -> str:
    """
    Xóa bỏ hoàn toàn NỘI DUNG nằm giữa các cặp ngoặc kép/đơn ("...", “...”, «...», '...').
    Nội dung trong ngoặc bị loại bỏ hoàn toàn (thay bằng khoảng trắng) để không bị bóc tách nhầm.
    """
    if not text:
        return ""
    # Xóa nội dung nằm giữa các dấu ngoặc kép, ngoặc đơn, ngoặc vuông và guillemets
    cleaned = re.sub(r'["“«\'‘][^"”»\'’]*["”»\'’]', " ", text)
    return cleaned


class RegexRelationExtractor:
    """
    Bộ bóc tách và tạo liên kết quan hệ pháp lý dựa trên quy tắc biểu thức chính quy (Regex).
    Hỗ trợ đối chiếu với tập mã chunk_id thực tế để gán target_id chuẩn 100%.
    """

    # Citation pattern nhận diện:
    # 1. [Tiền tố]: tại / quy định tại / theo quy định tại / nêu tại / theo / trừ trường hợp quy định tại...
    # 2. [Thân trích dẫn]: Các chuỗi tổ hợp Điều, Khoản, Điểm
    # 3. [Hậu tố kết thúc]: Tên/số hiệu văn bản cụ thể (VD: Nghị định số 68/2026/NĐ-CP) HOẶC cụm từ nội bộ (Nghị định này, Luật này, Điều này...)
    CITATION_PATTERN = re.compile(
        r"((?:theo\s+quy\s+định\s+tại|quy\s+định\s+tại|thực\s+hiện\s+theo|trừ\s+trường\s+hợp\s+quy\s+định\s+tại|"
        r"hướng\s+dẫn\s+tại|nêu\s+tại|chi\s+tiết\s+tại|theo|tại)\s+)"
        r"((?:(?:điểm\s+[a-z0-9.()]+\s*(?:,|và)?\s*)*"
        r"(?:khoản\s+\d+\s*(?:,|và)?\s*)*"
        r"(?:Điều\s+\d+|Điều\s+này)\s*(?:,|và)?\s*)+)"
        r"((?:của\s+)?(?:Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết)\s+(?:số\s+)?\d+[\/\d\w-]+(?:-[A-Z0-9]+)?|"
        r"(?:của\s+)?(?:Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết)\s+Quản\s+lý\s+thuế(?:\s+số\s+\d+[\/\d\w-]+)?|"
        r"(?:của\s+)?(?:Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết)\s+Thuế\s+thu\s+nhập\s+cá\s+nhân(?:\s+số\s+\d+[\/\d\w-]+)?|"
        r"(?:của\s+)?(?:Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết)\s+này|"
        r"Điều\s+này|khoản\s+này|điểm\s+này)?",
        re.IGNORECASE | re.UNICODE,
    )

    def extract_relations_from_chunk(
        self,
        chunk: Dict[str, Any],
        candidate_doc_ids: Optional[Set[str]] = None,
        doc_map: Optional[Dict[str, Dict[str, Any]]] = None,
        existing_chunk_ids: Optional[Set[str]] = None,
    ) -> List[Dict[str, str]]:
        """
        Bóc tách tất cả các quan hệ trích dẫn pháp lý từ một chunk duy nhất bằng Regex,
        đối chiếu linh hoạt với tập existing_chunk_ids.

        Args:
            chunk: Dictionary chứa dữ liệu chunk.
            candidate_doc_ids: Tập mã doc_id ứng viên.
            doc_map: Map catalog văn bản.
            existing_chunk_ids: Tập tất cả các mã chunk_id thực tế đang có.

        Returns:
            Danh sách các dictionary quan hệ: [{'chunk_id': ..., 'target_id': ..., 'evidence': ...}]
        """
        chunk_id = chunk.get("chunk_id", "")
        source_doc_id = chunk.get("doc_id", "")
        raw_text = chunk.get("text", "")
        levels = chunk.get("levels", {})

        current_article = levels.get("article")
        current_clause = levels.get("clause")

        if not raw_text:
            return []

        # 1. Loại bỏ hoàn toàn NỘI DUNG nằm giữa tất cả các cặp dấu ngoặc
        text_without_quotes = strip_quoted_text(raw_text)

        extracted_relations: List[Dict[str, str]] = []
        seen_targets: Set[Tuple[str, str]] = set()

        # 2. Tìm tất cả các cụm trích dẫn bằng Citation Pattern
        for match in self.CITATION_PATTERN.finditer(text_without_quotes):
            trigger_part = match.group(1) or ""
            body_part = match.group(2) or ""
            doc_scope_part = (match.group(3) or "").strip()

            # Bằng chứng (evidence) chính xác từ điểm bắt đầu đến điểm kết thúc Hậu tố
            evidence_str = match.group(0).strip()
            ev_lower = evidence_str.lower()

            if not any(k in ev_lower for k in ["điều", "khoản", "điểm"]):
                continue

            if "chương" in ev_lower:
                continue

            # Phân giải văn bản đích
            target_doc = resolve_target_doc_id(
                evidence=evidence_str,
                source_doc_id=source_doc_id,
                candidate_doc_ids=candidate_doc_ids,
                doc_map=doc_map,
            )

            if not target_doc:
                continue

            # Bóc tách các cặp (Điều, Khoản, Điểm) trong thân trích dẫn body_part
            # Tách nhỏ body_part theo các phân đoạn Điều
            articles_segments = re.split(r"(?=Điều\s+(?:\d+|này))", body_part, flags=re.IGNORECASE)

            for seg in articles_segments:
                seg_str = seg.strip()
                if not seg_str:
                    continue

                # Tìm số Điều
                art_match = re.search(r"Điều\s+(\d+|này)", seg_str, re.IGNORECASE)
                if not art_match:
                    continue

                art_val = art_match.group(1)
                articles: List[Optional[int]] = []
                if art_val.lower() == "này":
                    articles.append(current_article)
                else:
                    articles.append(int(art_val))

                # Tìm các Khoản trong phân đoạn này
                clauses: List[Optional[int]] = []
                cls_matches = re.findall(r"khoản\s+(\d+|này)", seg_str, re.IGNORECASE)
                for cls_v in cls_matches:
                    if cls_v.lower() == "này":
                        clauses.append(current_clause)
                    else:
                        clauses.append(int(cls_v))

                # Tìm các Điểm trong phân đoạn này
                points: List[Optional[str]] = []
                pt_matches = re.findall(r"điểm\s+([a-z0-9.()]+)", seg_str, re.IGNORECASE)
                for pt in pt_matches:
                    pt_clean = pt.strip().lower().replace("(", "").replace(")", "")
                    if "." in pt_clean:
                        pt_clean = pt_clean.split(".")[0]
                    points.append(pt_clean)

                # Tạo danh sách các candidate_target_id
                for art in articles:
                    if art is None:
                        continue

                    candidate_t_ids: List[str] = []
                    if not clauses:
                        c_id = build_target_id(target_doc, article=art)
                        if c_id:
                            candidate_t_ids.append(c_id)
                    else:
                        for cls in clauses:
                            if not points:
                                c_id = build_target_id(target_doc, article=art, clause=cls)
                                if c_id:
                                    candidate_t_ids.append(c_id)
                            else:
                                for pt in points:
                                    c_id = build_target_id(
                                        target_doc, article=art, clause=cls, point=pt
                                    )
                                    if c_id:
                                        candidate_t_ids.append(c_id)

                    # Đối chiếu candidate_t_ids với tập existing_chunk_ids thực tế
                    for cand_t_id in candidate_t_ids:
                        final_target_ids = match_target_to_existing_chunk_ids(
                            cand_t_id, existing_chunk_ids or set()
                        )

                        for final_t_id in final_target_ids:
                            if final_t_id and not is_self_target(chunk_id, final_t_id):
                                key = (final_t_id, evidence_str)
                                if key not in seen_targets:
                                    seen_targets.add(key)
                                    extracted_relations.append(
                                        {
                                            "chunk_id": chunk_id,
                                            "target_id": final_t_id,
                                            "evidence": evidence_str,
                                        }
                                    )

        return extracted_relations


def process_all_chunks(
    base_dir: Optional[str] = None,
    chunks_dir: Optional[str] = None,
    output_file: Optional[str] = None,
    catalog_path: Optional[str] = None,
    delay_between_requests: float = 0.0,
) -> None:
    """
    Đọc tất cả các file JSONL trong thư mục chunks, trích xuất quan hệ bằng Regex siêu tốc,
    đối chiếu với danh sách các chunk_id thực tế và xuất kết quả ra file references.jsonl.
    """
    if not base_dir:
        base_dir = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

    if not chunks_dir:
        chunks_dir = os.path.join(base_dir, "data", "processed", "chunks")

    if not output_file:
        output_file = os.path.join(
            base_dir, "data", "processed", "relations", "references.jsonl"
        )

    if not catalog_path:
        catalog_path = os.path.join(base_dir, "data", "catalog", "documents.json")

    print(f"📂 Đang nạp danh mục văn bản từ: {catalog_path}")
    doc_map, doc_relations = load_document_relations(catalog_path)
    print(f"✓ Đã nạp thông tin {len(doc_map)} văn bản từ catalog.\n")

    print(f"📂 Đang nạp danh sách toàn bộ các chunk_id thực tế từ: {chunks_dir}")
    existing_chunk_ids = load_all_existing_chunk_ids(chunks_dir)
    print(f"✓ Đã nạp {len(existing_chunk_ids)} chunk_id hợp lệ.\n")

    extractor = RegexRelationExtractor()

    jsonl_files: List[str] = []
    for root, _, files in os.walk(chunks_dir):
        for f in files:
            if f.endswith(".jsonl") and not f.startswith("."):
                jsonl_files.append(os.path.join(root, f))

    jsonl_files.sort()
    if not jsonl_files:
        print(f"❌ Không tìm thấy file chunk .jsonl nào trong: {chunks_dir}")
        return

    print(
        f"🔍 Tìm thấy {len(jsonl_files)} file JSONL. Bắt đầu bóc tách bằng Regex & đối chiếu chunk_id...\n"
    )

    total_chunks = 0
    total_relations = 0
    all_extracted_relations: List[Dict[str, str]] = []

    for file_path in jsonl_files:
        rel_path = os.path.relpath(file_path, base_dir)
        print(f"📄 Đang xử lý file: {rel_path}")

        file_chunks_count = 0
        file_relations_count = 0

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                file_chunks_count += 1
                total_chunks += 1

                try:
                    chunk = json.loads(line.strip())
                except Exception as e:
                    print(f"⚠️ Lỗi đọc JSON line: {e}")
                    continue

                source_doc_id = chunk.get("doc_id", "")
                candidate_ids = doc_relations.get(source_doc_id, {source_doc_id})

                relations = extractor.extract_relations_from_chunk(
                    chunk,
                    candidate_doc_ids=candidate_ids,
                    doc_map=doc_map,
                    existing_chunk_ids=existing_chunk_ids,
                )

                if relations:
                    all_extracted_relations.extend(relations)
                    file_relations_count += len(relations)
                    total_relations += len(relations)

        print(
            f"   └─ Hoàn thành file: {file_chunks_count} chunks | {file_relations_count} quan hệ bóc tách được"
        )

    # Ghi toàn bộ kết quả ra file references.jsonl
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for rel in all_extracted_relations:
            f.write(json.dumps(rel, ensure_ascii=False) + "\n")

    print("\n==================================================")
    print("🎉 HOÀN THÀNH BÓC TÁCH MỐI QUAN HỆ PHÁP LÝ (REGEX)!")
    print(f"📊 Tổng số chunks đã xử lý: {total_chunks}")
    print(f"🔗 Tổng số quan hệ xuất ra: {total_relations}")
    print(f"📁 Kết quả đã lưu tại: {output_file}")
    print("==================================================")


if __name__ == "__main__":
    process_all_chunks()

