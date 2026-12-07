import re
#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.        (authors:  Han Zhu)
# Licensed under the Apache License, Version 2.0.

"""Text processing utilities for TTS inference."""

from typing import List, Optional


MAJOR_SENTENCE_PUNCTUATION = set(".!?。！？\n\r…")
CLAUSE_PUNCTUATION = set(",;:，；：~、·—–")
SPLIT_PUNCTUATION = MAJOR_SENTENCE_PUNCTUATION | CLAUSE_PUNCTUATION
CLOSING_MARKS = {'"', "'", "）", ")", "]", "}", "》", ">", "」", "』", "】", "”", "’", "〉", "〕"}

END_PUNCTUATION = {
    ";", ":", ",", ".", "!", "?", "…", ")", "]", "}", '"', "'",
    "；", "：", "，", "。", "！", "？", "、", "……", "）", "】",
}

ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "rev.", "fr.", "hon.",
    "pres.", "gov.", "capt.", "gen.", "sen.", "rep.", "col.", "maj.", "lt.",
    "cmdr.", "sgt.", "cpl.", "co.", "corp.", "inc.", "ltd.", "est.", "dept.",
    "st.", "ave.", "blvd.", "rd.", "mt.", "ft.", "no.", "jan.", "feb.", "mar.",
    "apr.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.", "i.e.", "e.g.",
    "vs.", "etc.", "al.", "approx.", "fig.", "def.",
    "tp.", "tphcm.", "tx.", "tt.", "q.", "h.", "p.",
    "gs.", "pgs.", "ts.", "ths.", "bs.", "ds.", "kts.", "ls.",
    "tbt.", "bt.", "ct.", "ttg.", "ubnd.", "hđnd.", "nxb.", "v.v.", "vv.",
}


def _needs_space(a: str, b: str) -> bool:
    """Returns True if a space should be inserted between two text segments."""
    if not a or not b:
        return False
    if a[-1].isspace() or b[0].isspace():
        return False
    c1 = a[-1]
    c2 = b[0]
    fullwidth_cjk_punct = set("。，、！？：；（）「」『』【】《》〈〉〔〕“”‘’—–…·～")
    if c1 in fullwidth_cjk_punct or c2 in fullwidth_cjk_punct:
        return False
    is_cj1 = ('\u4e00' <= c1 <= '\u9fff') or ('\u3400' <= c1 <= '\u4dbf') or ('\u3040' <= c1 <= '\u30ff')
    is_cj2 = ('\u4e00' <= c2 <= '\u9fff') or ('\u3040' <= c2 <= '\u30ff') or ('\u3400' <= c2 <= '\u4dbf')
    if is_cj1 and is_cj2:
        return False
    if (is_cj1 and c2 in fullwidth_cjk_punct) or (c1 in fullwidth_cjk_punct and is_cj2):
        return False
    return True


def is_cjk_or_korean(text: str) -> bool:
    """Kiểm tra văn bản có chứa ký tự tiếng Hàn (Hangul), tiếng Trung, hoặc tiếng Nhật."""
    if not text:
        return False
    return any(
        ('\u3040' <= c <= '\u30ff') or
        ('\u4e00' <= c <= '\u9fff') or
        ('\u3400' <= c <= '\u4dbf') or
        ('\u31f0' <= c <= '\u31ff') or
        ('\uac00' <= c <= '\ud7af') or
        ('\u1100' <= c <= '\u11ff') or
        ('\u3130' <= c <= '\u318f')
        for c in text
    )


def _split_into_sentences(text: str) -> List[str]:
    """Splits raw text into full sentences based on major sentence boundaries."""
    sentences = []
    current = []
    tokens = list(text)
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if not current and sentences and (tok in MAJOR_SENTENCE_PUNCTUATION or tok in CLOSING_MARKS):
            sentences[-1].append(tok)
            i += 1
            continue
        current.append(tok)
        if tok in MAJOR_SENTENCE_PUNCTUATION:
            is_abbrev = False
            if tok == ".":
                if i + 1 < n and not tokens[i + 1].isspace() and tokens[i + 1] not in CLOSING_MARKS:
                    is_abbrev = True
                else:
                    j = i + 1
                    while j < n and (tokens[j].isspace() or tokens[j] in CLOSING_MARKS):
                        j += 1
                    next_char = tokens[j] if j < n else None
                    if next_char is not None and (next_char.islower() or next_char.isdigit()):
                        is_abbrev = True
                    else:
                        curr_str = "".join(current).strip()
                        if curr_str:
                            last_w = curr_str.split()[-1].lower()
                            if last_w in ("etc.", "v.v.", "vv."):
                                is_abbrev = False
                            elif last_w in ABBREVIATIONS:
                                is_abbrev = True
                            elif len(last_w) == 2 and last_w[0].isalpha() and last_w[1] == ".":
                                is_abbrev = True
                            elif re.match(r"^([a-z]+\.){2,}$", last_w):
                                is_abbrev = True
            if not is_abbrev:
                while i + 1 < n and tokens[i + 1] in CLOSING_MARKS:
                    i += 1
                    current.append(tokens[i])
                sentences.append(current)
                current = []
        i += 1
    if current:
        sentences.append(current)
    return ["".join(s).strip() for s in sentences if "".join(s).strip()]


VIETNAMESE_CONJUNCTIONS = [
    "ngay cả khi", "chính là lúc", "không những", "chẳng những",
    "để rồi", "nhưng lại", "thay vì", "khiến cho", "bởi vì", "cho nên",
    "đồng thời", "mặc dù", "thế nhưng", "vậy mà", "do đó", "tuy nhiên",
    "nhờ đó", "thành ra", "hơn nữa", "trái lại", "ngược lại", "sau đó",
    "trước khi", "sau khi", "trong khi", "qua đó", "cho tới", "cho đến",
    "khiến", "nhưng", "song", "còn", "khi", "sau", "để", "rồi", "và",
]

VIETNAMESE_SECONDARY_BREAKS = [
    "giai đoạn", "trước", "trong", "với", "nhờ", "bằng", "tại", "vụ", "về", "vì", "dù", "nếu", "từ", "giữa",
]

ENGLISH_CONJUNCTIONS = [
    "even though", "as if", "as though", "so that", "in order that",
    "because", "although", "though", "however", "therefore",
    "meanwhile", "furthermore", "moreover", "whereas", "while",
    "unless", "since", "before", "after", "until", "whenever",
    "wherever", "whether",
]

_KHI_GUARD_PREV = {
    "trừ", "từ", "ngay", "một", "mỗi", "có", "nhiều", "đôi", "vừa", "vì", "đến", "tới", "sau", "trước", "trong",
}

_NO_DANGLING_END_WORDS = {
    "ngày", "tháng", "năm", "phút", "giây", "giờ", "vòng", "hạng", "bảng", "mùa", "lần", "thứ",
    "mùng", "số", "của", "và", "với", "tại", "trong", "trên", "dưới", "cho", "từ", "đến", "tới",
    "khi", "để", "là", "bị", "được", "đã", "đang", "sẽ", "vẫn", "cũng", "chỉ", "các", "những",
    "một", "hai", "ba", "bốn", "tư", "lăm", "sáu", "bảy", "tám", "chín", "mười", "mươi", "linh",
    "trăm", "nghìn", "ngàn", "triệu", "tỷ", "phẩy", "không",
    "ngoại", "câu", "lạc", "huấn", "luyện", "đội", "thủ", "trung", "tiền", "hậu", "giám", "chủ",
    "toàn", "văn", "phán", "cầu", "dự", "hòa", "đánh", "giải", "bóng", "chiến", "phản", "kháng",
    "cựu", "chấn", "gân", "hợp", "đồng", "công", "bố", "trọng", "kết", "ngả", "bàn", "siêu",
    "manchester", "real", "ac", "inter", "bayern", "borussia", "newcastle", "aston",
    "crystal", "west", "nottingham", "tottenham", "bắc", "nam", "đông", "tây",
}


def _split_oversized_clause_smart(cl_str: str, chunk_len: int) -> List[str]:
    """Tách vế câu quá dài (> chunk_len) thông minh theo liên từ hoặc ranh giới từ an toàn."""
    if len(cl_str) <= chunk_len:
        return [cl_str]

    def _find_best_break(conj_list):
        best = -1
        low_s = cl_str.lower()
        for conj in conj_list:
            pattern = " " + conj + " "
            idx = 0
            while True:
                pos = low_s.find(pattern, idx)
                if pos == -1:
                    break
                split_pos = pos + 1
                prev_word = low_s[:pos].rstrip().split()[-1] if low_s[:pos].strip() else ""
                tail_chk = low_s[split_pos:split_pos + 10]
                if conj == "khi" and prev_word in _KHI_GUARD_PREV:
                    idx = pos + len(pattern)
                    continue
                if conj in ("sau", "trước") and tail_chk.startswith(("sau đó", "trước đó", "sau này", "trước đây")):
                    idx = pos + len(pattern)
                    continue
                if conj == "trước" and prev_word in ("mùa", "năm", "tháng", "tuần", "ngày", "trận", "hiệp", "vòng", "lần", "phút", "giây"):
                    idx = pos + len(pattern)
                    continue
                if int(0.28 * chunk_len) <= split_pos <= chunk_len and (len(cl_str) - split_pos) >= 18:
                    if split_pos > best:
                        best = split_pos
                idx = pos + len(pattern)
        return best

    best_pos = _find_best_break(VIETNAMESE_CONJUNCTIONS + ENGLISH_CONJUNCTIONS)
    if best_pos == -1:
        best_pos = _find_best_break(VIETNAMESE_SECONDARY_BREAKS)

    if best_pos != -1:
        return _split_oversized_clause_smart(cl_str[:best_pos].strip(), chunk_len) + _split_oversized_clause_smart(cl_str[best_pos:].strip(), chunk_len)

    words = cl_str.split(" ")
    if len(words) > 1:
        sub_clauses = []
        idx_w = 0
        total_w = len(words)
        while idx_w < total_w:
            cur_w_chunk = []
            cur_len = 0
            while idx_w < total_w:
                w = words[idx_w]
                w_len = len(w) + (1 if cur_w_chunk else 0)
                if cur_len + w_len <= chunk_len or not cur_w_chunk:
                    if len(w) > chunk_len and not cur_w_chunk:
                        for c_i in range(0, len(w), chunk_len):
                            sub_clauses.append(w[c_i : c_i + chunk_len])
                        idx_w += 1
                        break
                    cur_w_chunk.append(w)
                    cur_len += w_len
                    idx_w += 1
                else:
                    break
            if not cur_w_chunk:
                continue
            if idx_w < total_w and len(cur_w_chunk) > 3:
                backsteps = 0
                while len(cur_w_chunk) > 3 and backsteps < 8:
                    tail_clean = cur_w_chunk[-1].strip(",.;:!?\"'()").lower()
                    if tail_clean in _NO_DANGLING_END_WORDS:
                        cur_w_chunk.pop()
                        idx_w -= 1
                        backsteps += 1
                    else:
                        break
            sub_clauses.append(" ".join(cur_w_chunk))
        return sub_clauses
    return [cl_str[idx : idx + chunk_len] for idx in range(0, len(cl_str), chunk_len)]


def _split_oversized_sentence(sentence: str, chunk_len: int) -> List[str]:
    if len(sentence) <= chunk_len:
        return [sentence]
    clauses = []
    curr = []
    for idx, tok in enumerate(sentence):
        curr.append(tok)
        if tok in CLAUSE_PUNCTUATION:
            if tok == "," and 0 < idx < len(sentence) - 1 and sentence[idx - 1].isdigit() and sentence[idx + 1].isdigit():
                continue
            clauses.append("".join(curr))
            curr = []
    if curr:
        clauses.append("".join(curr))

    sub_clauses = []
    for cl in clauses:
        cl_str = cl.strip()
        if not cl_str:
            continue
        if len(cl_str) <= chunk_len:
            sub_clauses.append(cl_str)
        else:
            sub_clauses.extend(_split_oversized_clause_smart(cl_str, chunk_len))

    merged = []
    curr_c = ""
    for cl in sub_clauses:
        sep = " " if _needs_space(curr_c, cl) else ""
        candidate = (curr_c + sep + cl) if curr_c else cl
        if len(candidate) <= chunk_len:
            curr_c = candidate
        else:
            if curr_c:
                merged.append(curr_c)
            curr_c = cl
    if curr_c:
        merged.append(curr_c)

    min_tail = 24 if is_cjk_or_korean(sentence) else 40
    if len(merged) > 1 and len(merged[-1]) < min_tail:
        last_piece = merged[-1]
        prev_piece = merged[-2]
        sep = " " if _needs_space(prev_piece, last_piece) else ""
        if len(prev_piece) + len(sep) + len(last_piece) <= int(chunk_len * 1.15):
            merged[-2] = prev_piece + sep + last_piece
            merged.pop()
    return merged


def _guide_vietnamese_prosody(text: str) -> str:
    """Bảo toàn 100% dấu câu và cấu trúc từ ghép nguyên bản của kịch bản tiếng Việt."""
    return text


def chunk_text_punctuation(
    text: str,
    chunk_len: int,
    min_chunk_len: Optional[int] = None,
) -> List[str]:
    """Chia văn bản theo câu / cụm hơi tối ưu cho VieNeu-TTS (tôn trọng xuống dòng \\n)."""
    if not text or not text.strip():
        return []

    text = _guide_vietnamese_prosody(text)
    is_cjk = is_cjk_or_korean(text)
    short_merge_thresh = 55 if is_cjk else 85

    raw_lines = [ln.strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    if not raw_lines:
        return []

    all_line_chunks: List[str] = []
    for line_str in raw_lines:
        raw_sentences = _split_into_sentences(line_str)
        atomic_units = []
        for s in raw_sentences:
            if len(s) > chunk_len:
                atomic_units.extend(_split_oversized_sentence(s, chunk_len))
            else:
                atomic_units.append(s)

        line_merged: List[str] = []
        current_chunk = ""
        for unit in atomic_units:
            if not current_chunk:
                current_chunk = unit
                continue
            sep = " " if _needs_space(current_chunk, unit) else ""
            candidate = current_chunk + sep + unit
            if len(candidate) <= chunk_len and (len(current_chunk) < short_merge_thresh or len(unit) < short_merge_thresh):
                current_chunk = candidate
            else:
                line_merged.append(current_chunk)
                current_chunk = unit
        if current_chunk:
            line_merged.append(current_chunk)

        if min_chunk_len is not None and len(line_merged) > 1:
            final_line = []
            i = 0
            while i < len(line_merged):
                ch = line_merged[i]
                if len(ch) < min_chunk_len:
                    prev_ends_sent = bool(final_line and final_line[-1].rstrip()[-1:] in MAJOR_SENTENCE_PUNCTUATION)
                    cur_ends_sent = bool(ch.rstrip()[-1:] in MAJOR_SENTENCE_PUNCTUATION)
                    if (i == 0 or (prev_ends_sent and not cur_ends_sent)) and i + 1 < len(line_merged):
                        sep = " " if _needs_space(ch, line_merged[i + 1]) else ""
                        line_merged[i + 1] = ch + sep + line_merged[i + 1]
                        i += 1
                        continue
                    if final_line:
                        sep = " " if _needs_space(final_line[-1], ch) else ""
                        final_line[-1] = final_line[-1] + sep + ch
                        i += 1
                        continue
                final_line.append(ch)
                i += 1
            line_merged = final_line

        all_line_chunks.extend(c.strip() for c in line_merged if c.strip())

    return all_line_chunks


def add_punctuation(text: str):
    """Add punctuation if there is not in the end of text."""
    text = text.strip()
    if not text:
        return text
    if text[-1] not in END_PUNCTUATION:
        is_chinese = any("\u4e00" <= char <= "\u9fff" for char in text)
        text += "。" if is_chinese else "."
    return text
