"""
VieNeu-TTS Non-Verbal, Sports Normalization & Pronunciation Control Studio.

Provides native support for:
1. VieNeu-TTS v3 Turbo Native Emotion Cues:
   [cười], [thở dài], [hắng giọng]
   (Auto-maps aliases [laugh]/[laughter]/[cuoi] -> [cười], [sigh]/[tho-dai] -> [thở dài],
   [clear-throat]/[hang-giong] -> [hắng giọng], and strips incompatible legacy tags).
2. Temporal Pause Controls: [pause:0.5s], [pause:1.0s], [pause], etc.
3. Sports & Text Normalizers (scores, U17-U23, tournament groups, decimals, dates).
4. Clean Pronunciation Lexicon & Inline Phonetic Substitution: {từ_gốc|cách_đọc}.
"""

import os
import re
import json
import shutil
import logging
from typing import Dict, List, Tuple, Any, Optional

# ==============================================================================
# 1. USER DATA DIRECTORY & ONE-TIME LEGACY MIGRATION
# ==============================================================================


def get_project_root_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def get_user_data_dir(base_dir: Optional[str] = None) -> str:
    root = base_dir if base_dir is not None else get_project_root_dir()
    return os.path.join(root, "user_data", "vieneu")


def migrate_legacy_user_data(base_dir: Optional[str] = None) -> int:
    """
    Non-destructive 1-time copy from legacy user_data/omnivoice/ -> user_data/vieneu/.
    Only copies files missing in user_data/vieneu/ so newer VieNeu settings or custom voices
    are never overwritten.
    """
    root = base_dir if base_dir is not None else get_project_root_dir()
    legacy_dir = os.path.join(root, "user_data", "omnivoice")
    target_dir = os.path.join(root, "user_data", "vieneu")
    if not os.path.isdir(legacy_dir):
        return 0

    copied = 0
    os.makedirs(target_dir, exist_ok=True)
    for cur_root, _dirs, files in os.walk(legacy_dir):
        rel = os.path.relpath(cur_root, legacy_dir)
        dst_dir = target_dir if rel == "." else os.path.join(target_dir, rel)
        os.makedirs(dst_dir, exist_ok=True)
        for fn in files:
            src_fp = os.path.join(cur_root, fn)
            dst_fp = os.path.join(dst_dir, fn)
            if not os.path.exists(dst_fp):
                try:
                    shutil.copy2(src_fp, dst_fp)
                    copied += 1
                except Exception as exc:
                    logging.warning(f"Failed migrating legacy file {src_fp} -> {dst_fp}: {exc}")
    return copied


# ==============================================================================
# 2. NATIVE TAG CATALOG & METADATA (VIENEU-TTS V3 TURBO)
# ==============================================================================

NATIVE_NON_VERBAL_TAGS: Dict[str, Dict[str, Any]] = {
    "[cười]": {
        "tag": "[cười]",
        "name": "Cười tự nhiên ([cười])",
        "icon": "😄",
        "category": "vocal_gesture",
        "category_name": "Biểu cảm tự nhiên VieNeu",
        "desc": "Tiếng cười khúc khích / bật cười tự nhiên do VieNeu v3 Turbo huấn luyện gốc",
        "example": "Pha bóng đó thật sự bất ngờ [cười], ngay cả thủ môn cũng không kịp phản ứng.",
    },
    "[thở dài]": {
        "tag": "[thở dài]",
        "name": "Thở dài cảm xúc ([thở dài])",
        "icon": "😮‍💨",
        "category": "vocal_gesture",
        "category_name": "Biểu cảm tự nhiên VieNeu",
        "desc": "Tiếng thở dài nhẹ nhõm, tiếc nuối hoặc sâu lắng",
        "example": "Một cơ hội mười mươi vừa trôi qua đáng tiếc [thở dài].",
    },
    "[hắng giọng]": {
        "tag": "[hắng giọng]",
        "name": "Hắng giọng nhấn nhịp ([hắng giọng])",
        "icon": "🎙️",
        "category": "vocal_gesture",
        "category_name": "Biểu cảm tự nhiên VieNeu",
        "desc": "Hắng giọng lấy đà trước khi thông báo tin nóng hoặc đổi chủ đề",
        "example": "[hắng giọng] Và thông tin đáng chú ý tiếp theo trong bản tin đêm nay...",
    },
}

TAG_ALIASES: Dict[str, str] = {
    "laugh": "[cười]",
    "laughter": "[cười]",
    "chuckle": "[cười]",
    "snicker": "[cười]",
    "cuoi": "[cười]",
    "cười": "[cười]",
    "sigh": "[thở dài]",
    "tho-dai": "[thở dài]",
    "tho dai": "[thở dài]",
    "thở dài": "[thở dài]",
    "breath": "[thở dài]",
    "clear-throat": "[hắng giọng]",
    "clear throat": "[hắng giọng]",
    "hang-giong": "[hắng giọng]",
    "hang giong": "[hắng giọng]",
    "hắng giọng": "[hắng giọng]",
}

_LEGACY_UNSUPPORTED_TAGS = {
    "confirmation-en", "xac-nhan", "uh-huh", "yeah",
    "question-en", "question-ah", "question-oh", "question-ei", "question-yi", "hoi",
    "surprise-ah", "surprise-oh", "surprise-wa", "surprise-yo", "gasp", "wow", "yo",
    "dissatisfaction-hnn", "displeasure", "humph", "ham-huc",
}

PAUSE_PRESETS: List[Tuple[str, str, float]] = [
    ("[pause:0.3s]", "⏱️ Nghỉ siêu ngắn (0.3s) - Ngắt nhịp nhẹ", 0.3),
    ("[pause:0.5s]", "⏱️ Nghỉ vừa (0.5s) - Chuyển ý nhanh", 0.5),
    ("[pause:0.8s]", "⏱️ Nghỉ lắng đọng (0.8s) - Nhấn cảm xúc", 0.8),
    ("[pause:1.0s]", "⏱️ Nghỉ sâu (1.0s) - Chốt điểm nhấn", 1.0),
    ("[pause:1.5s]", "⏱️ Nghỉ dài (1.5s) - Chuyển mục bản tin", 1.5),
    ("[pause:2.0s]", "⏱️ Chuyển cảnh (2.0s) - Sang phân cảnh mới", 2.0),
]

_ALIAS_PATTERN = re.compile(r"\[([^\[\]]+)\]", re.IGNORECASE)
_PAUSE_PATTERN = re.compile(r"\[pause(?::([0-9.]+)s?)?\]", re.IGNORECASE)
_INLINE_PHONETIC_PATTERN = re.compile(r"\{([^{}|]+)\|([^{}|]+)\}")


def normalize_script_tags(text: str) -> str:
    """
    Chuẩn hóa tag biểu cảm sang 3 thẻ VieNeu gốc ([cười], [thở dài], [hắng giọng]),
    giữ nguyên [pause:Xs] và gỡ bỏ thẻ OmniVoice cũ không tương thích để tránh đọc thành chữ.
    """
    if not text or "[" not in text:
        return text

    def _replace_alias(match: re.Match) -> str:
        full_match = match.group(0)
        inner = match.group(1).lower().strip()
        if inner.startswith("pause"):
            return full_match
        if inner in TAG_ALIASES:
            return TAG_ALIASES[inner]
        if inner in _LEGACY_UNSUPPORTED_TAGS or any(
            inner.startswith(p) for p in ("question-", "surprise-", "confirmation-", "dissatisfaction-")
        ):
            return ""
        return full_match

    cleaned = _ALIAS_PATTERN.sub(_replace_alias, text)
    return re.sub(r" {2,}", " ", cleaned).strip()


def parse_inline_pronunciation(text: str) -> str:
    """Thay thế cú pháp {từ_gốc|cách_đọc} -> cách_đọc."""
    if not text or "{" not in text or "|" not in text:
        return text

    def _replace_pron(match: re.Match) -> str:
        _orig = match.group(1).strip()
        reading = match.group(2).strip()
        return reading if reading else _orig

    return _INLINE_PHONETIC_PATTERN.sub(_replace_pron, text)


def get_lexicon_file_path(base_dir: Optional[str] = None) -> str:
    return os.path.join(get_user_data_dir(base_dir), "pronunciation_lexicon.json")


# ==============================================================================
# 3. CLEAN PRONUNCIATION LEXICON FOR VIENEU-TTS (BILINGUAL VI + EN NATIVE)
# ==============================================================================
DEFAULT_PRONUNCIATION_LEXICON: Dict[str, str] = {
    "HLV": "huấn luyện viên",
    "CLB": "câu lạc bộ",
    "ĐTQG": "đội tuyển quốc gia",
    "ĐTVN": "đội tuyển Việt Nam",
    "euro": "ơ rô",
    "Declan Rice": "<en>Declan Rice</en>",
    "The Telegraph": "<en>The Telegraph</en>",
    "The Sun on Sunday": "<en>The Sun on Sunday</en>",
    "The Sun": "<en>The Sun</en>",
    "Kuching": "Ku ching",
    "Phnom Penh": "Phờ nôm Pênh",
    "Svay Rieng": "Sờ vay Riêng",
    "Tampines": "Tam pi nét",
    "Shenhua": "Sen hoa",
    "Kitchee": "Kít chi",
    "Xie Pengfei": "Siê Pêng phây",
    "Pengfei": "Pêng phây",
    "Safawi Rasid": "Sa pha uy Ra sít",
    "Dae-won": "Đê uôn",
}

_U_TEAM_AGE_MAP: Dict[str, str] = {
    "12": "mười hai", "13": "mười ba", "14": "mười bốn", "15": "mười lăm",
    "16": "mười sáu", "17": "mười bảy", "18": "mười tám", "19": "mười chín",
    "20": "hai mươi", "21": "hai mươi mốt", "22": "hai mươi hai", "23": "hai mươi ba",
}

_GROUP_LETTER_MAP: Dict[str, str] = {
    "A": "A", "B": "Bê", "C": "Xê", "D": "Đê", "E": "E", "F": "Ép",
    "G": "Gờ", "H": "Hát", "I": "Y", "J": "Giây", "K": "Ca", "L": "Lờ",
}

_SCORE_NUM_MAP: Dict[int, str] = {
    0: "không", 1: "một", 2: "hai", 3: "ba", 4: "bốn", 5: "năm",
    6: "sáu", 7: "bảy", 8: "tám", 9: "chín", 10: "mười", 11: "mười một",
    12: "mười hai", 13: "mười ba", 14: "mười bốn", 15: "mười lăm",
}

_U_TEAM_PATTERN = re.compile(r"(?<![^\W_])[Uu]-?(1[2-9]|2[0-3])(?![^\W_])")
_GROUP_LETTER_PATTERN = re.compile(r"(?<![^\W_])([Bb]ảng)\s+([A-L])(?![^\W_])")
_DATE_HYPHEN_PATTERN = re.compile(r"(?i)(?<![^\W_])(ngày|đêm|sáng|chiều|tối|hôm)\s+(\d{1,2})\s*[-/]\s*(\d{1,2})(?![\d\-/])")
_ADDED_TIME_PATTERN = re.compile(r"(?<![\d])\b(45|90|105|120)\s*\+\s*(\d{1,2})\b(?![\d])")
_FORMATION_PATTERN = re.compile(r"(?<![\d\-/])\b([3-5])-([1-5])-([1-5])(?:-([1-3]))?\b(?![\d\-/])")
_SCORELINE_PATTERN = re.compile(r"(?<![\d\-/])\b(\d{1,2})-(\d{1,2})\b(?![\d\-/]|\.\d)")
_NON_SCORE_PRE_WORDS = re.compile(r"(?i)(?:từ|khoảng|tầm|cỡ|chừng|ngày|tháng|năm|giai\s+đoạn)\s+$")
_NON_SCORE_POST_WORDS = re.compile(r"(?i)^\s*(?:ngày|tháng|năm|giờ|phút|giây|tuần|lần|người|tuổi|km|m|kg|triệu|tỷ|nghìn|ngàn)\b")
_BRACKET_TAG_PATTERN = re.compile(r"(?:<en>.*?</en>|\[[^\[\]\r\n]+\])", re.IGNORECASE | re.DOTALL)
_DOT_THOUSANDS_PATTERN = re.compile(r"(?<![\w.,])([1-9]\d{0,2})\.(\d{3})(?![\w.,])")
_DECIMAL_PERCENT_PATTERN = re.compile(r"(?<!\d)(\d{1,4}),(\d{1,2})\s*(?:%|phần\s+trăm\b)")
_DECIMAL_NUMBER_PATTERN = re.compile(r"(?<!\d)(\d{1,4}),(\d{1,2})(?!\d)")
_PERCENT_INT_PATTERN = re.compile(r"(?<!\d)(\d{1,4})\s*%")
_YEAR_RANGE_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\s*[-–]\s*(19\d{2}|20\d{2})\b")
_MONTH_FOUR_PATTERN = re.compile(r"(?i)\b(tháng)\s+4\b(?![.,/\-]\d)")
_MULTI_DIGIT_INT_PATTERN = re.compile(r"(?<![\w\-/:])(?<!\d[.,])([1-9]\d{1,5})(?![\w\-/:%]|[.,]\d)")
_SINGLE_DIGIT_PATTERN = re.compile(r"(?<![\w\-/:])(?<!\d[.,])([0-9])(?![\w\-/:%]|[.,]\d)")

_VN_EXCLUSIVE_WORD_CHARS = re.compile(r"(?i)[ăâđơưằẳẵắặầẩẫấậềểễếệồổỗốộờởỡớợừửữứựảạẻẽẹỉĩịỏọủũụỳỷỹỵ]")
_NON_VN_EURO_CHARS = re.compile(r"[çÇšŠćĆčČžŽñÑğĞşŞłŁøØåÅäÄöÖüÜß]")
_VOWEL_CLUSTER_RE = re.compile(r"(?i)[aeiouyàáâãäåèéêëìíîïòóôõöøùúûüýÿ]+")
_FOREIGN_CHAR_TRANSLIT = str.maketrans({
    "ç": "s", "Ç": "S", "š": "sh", "Š": "Sh", "ć": "ch", "Ć": "Ch",
    "č": "ch", "Č": "Ch", "ž": "zh", "Ž": "Zh", "ñ": "nh", "Ñ": "Nh",
    "ğ": "g", "Ğ": "G", "ş": "sh", "Ş": "Sh", "ł": "l", "Ł": "L",
    "ø": "o", "Ø": "O", "å": "a", "Å": "A", "ä": "a", "Ä": "A",
    "ö": "o", "Ö": "O", "ü": "u", "Ü": "U", "ß": "ss",
})
_VN_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")


def _strip_foreign_multisyllable_accents(text: str) -> str:
    import unicodedata

    def _clean_tok(m: re.Match) -> str:
        tok = m.group(0)
        if tok.isascii() or _VN_EXCLUSIVE_WORD_CHARS.search(tok):
            return tok
        has_euro_char = bool(_NON_VN_EURO_CHARS.search(tok)) or ("oã" in tok.lower()) or ("aõ" in tok.lower())
        if not has_euro_char and len(_VOWEL_CLUSTER_RE.findall(tok)) < 2:
            return tok
        decomposed = unicodedata.normalize("NFKD", tok.translate(_FOREIGN_CHAR_TRANSLIT))
        return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")

    return re.sub(r"(?<![\w\-])[A-Za-zÀ-ỹĀ-ž]{3,}(?![\w\-])", _clean_tok, text)


def _vn_under_100(n: int) -> str:
    if n < 10:
        return _VN_DIGITS[n]
    if n < 20:
        ones = n % 10
        return "mười" if ones == 0 else ("mười lăm" if ones == 5 else f"mười {_VN_DIGITS[ones]}")
    tens, ones = divmod(n, 10)
    base = f"{_VN_DIGITS[tens]} mươi"
    if ones == 0:
        return base
    if ones == 1:
        return f"{base} mốt"
    if ones == 4:
        return f"{base} tư"
    if ones == 5:
        return f"{base} lăm"
    return f"{base} {_VN_DIGITS[ones]}"


def _vn_under_1000(n: int) -> str:
    if n < 100:
        return _vn_under_100(n)
    hundreds, rem = divmod(n, 100)
    base = f"{_VN_DIGITS[hundreds]} trăm"
    if rem == 0:
        return base
    if rem < 10:
        return f"{base} linh {_VN_DIGITS[rem]}"
    return f"{base} {_vn_under_100(rem)}"


def _vn_int_to_words(n: int) -> str:
    if n < 0:
        return f"âm {_vn_int_to_words(-n)}"
    if n < 1000:
        return _vn_under_1000(n)
    thousands, rem = divmod(n, 1000)
    base = f"{_vn_under_1000(thousands)} nghìn"
    if rem == 0:
        return base
    if rem < 10:
        return f"{base} không trăm linh {_VN_DIGITS[rem]}"
    if rem < 100:
        return f"{base} không trăm {_vn_under_100(rem)}"
    return f"{base} {_vn_under_1000(rem)}"


def _vn_decimal_to_words(int_str: str, frac_str: str) -> str:
    int_word = _vn_int_to_words(int(int_str))
    if len(frac_str) == 1:
        frac_word = _VN_DIGITS[int(frac_str)]
    elif len(frac_str) == 2 and frac_str[0] != "0":
        frac_word = _vn_under_100(int(frac_str))
    else:
        frac_word = " ".join(_VN_DIGITS[int(ch)] for ch in frac_str)
    return f"{int_word} phẩy {frac_word}"


def normalize_vietnamese_sports_and_text(text: str) -> str:
    if not text:
        return text
    protected_tags: List[str] = []

    def _mask_tag(m: re.Match) -> str:
        idx = len(protected_tags)
        protected_tags.append(m.group(0))
        return f"__NVTAG_{idx}__"

    result = _BRACKET_TAG_PATTERN.sub(_mask_tag, text)
    result = _strip_foreign_multisyllable_accents(result)
    result = _U_TEAM_PATTERN.sub(lambda m: f"U {_U_TEAM_AGE_MAP.get(m.group(1), m.group(1))}", result)
    result = _GROUP_LETTER_PATTERN.sub(lambda m: f"{m.group(1)} {_GROUP_LETTER_MAP.get(m.group(2), m.group(2))}", result)

    def _repl_date(m: re.Match) -> str:
        d_val, m_val = int(m.group(2)), int(m.group(3))
        if 1 <= d_val <= 31 and 1 <= m_val <= 12:
            return f"{m.group(1)} {d_val} tháng {m_val}"
        return m.group(0)

    result = _DATE_HYPHEN_PATTERN.sub(_repl_date, result)
    result = _ADDED_TIME_PATTERN.sub(lambda m: f"{_vn_int_to_words(int(m.group(1)))} cộng {_vn_int_to_words(int(m.group(2)))}", result)
    result = _FORMATION_PATTERN.sub(lambda m: "-".join(_VN_DIGITS[int(g)] for g in m.groups() if g is not None), result)

    def _repl_score(m: re.Match) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        if a not in _SCORE_NUM_MAP or b not in _SCORE_NUM_MAP:
            return m.group(0)
        start, end = m.span()
        before = result[max(0, start - 20):start]
        after = result[end:min(len(result), end + 20)]
        if _NON_SCORE_PRE_WORDS.search(before):
            return m.group(0)
        if _NON_SCORE_POST_WORDS.search(after) and a != 0 and b != 0 and a < b:
            return m.group(0)
        return f"{_SCORE_NUM_MAP[a]} đều" if a == b else f"{_SCORE_NUM_MAP[a]} {_SCORE_NUM_MAP[b]}"

    result = _SCORELINE_PATTERN.sub(_repl_score, result)
    result = _DOT_THOUSANDS_PATTERN.sub(lambda m: _vn_int_to_words(int(m.group(1)) * 1000 + int(m.group(2))), result)
    result = _DECIMAL_PERCENT_PATTERN.sub(lambda m: f"{_vn_decimal_to_words(m.group(1), m.group(2))} phần trăm", result)
    result = _DECIMAL_NUMBER_PATTERN.sub(lambda m: _vn_decimal_to_words(m.group(1), m.group(2)), result)
    result = _PERCENT_INT_PATTERN.sub(lambda m: f"{_vn_int_to_words(int(m.group(1)))} phần trăm", result)
    result = _YEAR_RANGE_PATTERN.sub(lambda m: f"{_vn_int_to_words(int(m.group(1)))} đến {_vn_int_to_words(int(m.group(2)))}", result)
    result = _MONTH_FOUR_PATTERN.sub(lambda m: f"{m.group(1)} tư", result)
    result = _MULTI_DIGIT_INT_PATTERN.sub(lambda m: _vn_int_to_words(int(m.group(1))), result)
    result = _SINGLE_DIGIT_PATTERN.sub(lambda m: _VN_DIGITS[int(m.group(1))], result)

    for idx, orig_tag in enumerate(protected_tags):
        result = result.replace(f"__NVTAG_{idx}__", orig_tag)
    return result


def load_pronunciation_lexicon(base_dir: Optional[str] = None, include_defaults: bool = True) -> Dict[str, str]:
    path = get_lexicon_file_path(base_dir)
    loaded_dict: Dict[str, str] = {}
    file_exists = os.path.exists(path)
    if file_exists:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    loaded_dict = {str(k): str(v) for k, v in data.items()}
        except Exception as e:
            logging.warning(f"Failed to load pronunciation lexicon from {path}: {e}")
    if base_dir is None and include_defaults:
        merged = dict(DEFAULT_PRONUNCIATION_LEXICON)
        merged.update(loaded_dict)
        if not file_exists:
            save_pronunciation_lexicon(merged, base_dir=None)
        return merged
    return loaded_dict


def save_pronunciation_lexicon(lexicon: Dict[str, str], base_dir: Optional[str] = None) -> bool:
    path = get_lexicon_file_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(lexicon, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logging.error(f"Failed to save pronunciation lexicon to {path}: {e}")
        return False


def apply_pronunciation_lexicon(text: str, lexicon: Optional[Dict[str, str]] = None, base_dir: Optional[str] = None) -> str:
    if not text:
        return text
    if lexicon is None:
        lexicon = load_pronunciation_lexicon(base_dir)
    result = text
    if lexicon:
        clean_entries = {k.strip(): v for k, v in lexicon.items() if k and k.strip()}
        if clean_entries:
            lookup_exact = dict(clean_entries)
            lookup_lower = {k.lower(): v for k, v in clean_entries.items()}
            sorted_keys = sorted(clean_entries.keys(), key=len, reverse=True)
            escaped_alt = "|".join(re.escape(k) for k in sorted_keys)
            combined_pattern = re.compile(rf"(?i)(?<![^\W_])(?:{escaped_alt})(?![^\W_])")

            def _replace_match(m: re.Match) -> str:
                matched_str = m.group(0)
                return lookup_exact[matched_str] if matched_str in lookup_exact else lookup_lower.get(matched_str.lower(), matched_str)

            result = combined_pattern.sub(_replace_match, result)
    return parse_inline_pronunciation(result)


def split_script_with_pauses(text: str) -> List[Tuple[str, float]]:
    if not text:
        return []
    if not _PAUSE_PATTERN.search(text):
        return [(text.strip(), 0.0)]
    segments: List[Tuple[str, float]] = []
    last_end = 0
    for match in _PAUSE_PATTERN.finditer(text):
        start, end = match.span()
        seg_text = text[last_end:start].strip()
        dur_str = match.group(1)
        try:
            pause_dur = float(dur_str) if dur_str else 0.5
        except ValueError:
            pause_dur = 0.5
        pause_dur = max(0.05, min(pause_dur, 10.0))
        if seg_text:
            segments.append((seg_text, pause_dur))
        elif segments:
            prev_text, prev_dur = segments[-1]
            segments[-1] = (prev_text, prev_dur + pause_dur)
        else:
            segments.append(("", pause_dur))
        last_end = end
    if last_end < len(text):
        trailing_text = text[last_end:].strip()
        if trailing_text:
            segments.append((trailing_text, 0.0))
    return segments


_VIETNAMESE_VOWELS_ACCENTED = re.compile(r"[ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]")
_VIETNAMESE_UNIQUE_CHARS = re.compile(r"(?i)[ăâđơưằẳẵắặầẩẫấậềểễếệồổỗốộờởỡớợừửữứựảạẻẽẹỉĩịỏọủũụỳỷỹýỵ]")
_VIETNAMESE_COMMON_WORDS = re.compile(r"(?i)(?<![^\W_])(?:và|của|những|các|trong|với|được|không|trận|thắng|thua|hòa|phút|ngày|tháng|bảng|điểm|đội|tuyển)(?![^\W_])")
_FOREIGN_STRICT_HINT = re.compile(
    r"(?i)(?:[fjwz]|aa|ee|oo|ll|ss|tt|ff|rr|ck|tz|sch|sh|zh|(?:[bdfklqrstvxz]|(?<!n)g)$|"
    r"(?:bl|br|cl|cr|dr|fl|fr|gl|gr|pl|pr|sc|sk|sl|sm|sn|sp|st|sw|tw|wr|mp|nd|nt|rk|rt|rs|ld|lt|lv|rv|rg|rn|rm))"
)


def is_vietnamese_context(text: str, language: Optional[str] = None) -> bool:
    if language is not None:
        lang_norm = str(language).strip().lower()
        if lang_norm in ("vi", "vie", "vietnamese", "tiếng việt", "tieng viet"):
            return True
        if lang_norm and lang_norm != "auto":
            return False
    if not text:
        return False
    return bool(_VIETNAMESE_UNIQUE_CHARS.search(text) or _VIETNAMESE_COMMON_WORDS.search(text))


def scan_unmapped_foreign_words(text: str, lexicon: Optional[Dict[str, str]] = None) -> List[str]:
    if not text:
        return []
    if lexicon is None:
        lexicon = load_pronunciation_lexicon()
    stripped = normalize_vietnamese_sports_and_text(text)
    stripped = re.sub(r"<en>.*?</en>", " ", stripped, flags=re.IGNORECASE | re.DOTALL)
    if lexicon:
        clean_keys = sorted([k.strip() for k in lexicon.keys() if k and k.strip()], key=len, reverse=True)
        if clean_keys:
            escaped_alt = "|".join(re.escape(k) for k in clean_keys)
            stripped = re.compile(rf"(?i)(?<![^\W_])(?:{escaped_alt})(?![^\W_])").sub(" ", stripped)
    known_lower = {k.lower() for k in (lexicon or {}).keys()}
    candidates: List[str] = []
    seen = set()
    for tok in re.findall(r"\b[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ\-']+\b", stripped):
        low = tok.lower()
        if low in known_lower or low in seen or _VIETNAMESE_VOWELS_ACCENTED.search(low):
            continue
        if "-" in tok or _FOREIGN_STRICT_HINT.search(low):
            seen.add(low)
            candidates.append(tok)
    return candidates


_LONG_CLAUSE_BREAK_RE = re.compile(
    r"(?i)\s+(?=(?:sau khi|trước khi|trong khi|qua đó|mặc dù|khiến|nhưng|song|khi|sau|để)\b)"
)
_KHI_PREV_GUARD = {
    "trừ", "từ", "ngay", "một", "mỗi", "có", "nhiều", "đôi", "vừa", "vì", "đến", "tới", "sau", "trước", "trong",
}


def insert_soft_breath_commas_vi(text: str, min_words: int = 28, min_side_words: int = 7) -> str:
    """
    Chỉ chèn dấu phẩy ngắt nhịp mềm ở các câu siêu dài không có dấu ngắt (>= 28 từ)
    ngay trước liên từ mệnh đề an toàn; tuyệt đối không cắt 'trừ khi', 'từ khi',
    'ngay khi', 'một khi', 'nhiều khi', 'đôi khi', 'sau khi', 'trước khi', 'trong khi', 'sau đó'.
    """
    if not text:
        return text

    parts = re.split(r"([.!?…,:;—–]+(?:\s+|$))", text)
    out: List[str] = []
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        delim = parts[idx + 1] if (idx + 1) < len(parts) else ""
        if not seg or not seg.strip() or "[" in seg:
            out.append(seg + delim)
            continue

        words = re.findall(r"[0-9A-Za-zÀ-ỹ]+", seg)
        if len(words) < min_words:
            out.append(seg + delim)
            continue

        candidates: List[int] = []
        for m in _LONG_CLAUSE_BREAK_RE.finditer(seg):
            pos = m.start()
            after_slice = seg[m.end():m.end() + 12].lower()
            if after_slice.startswith(("sau đó", "trước đó", "sau này", "trước đây")):
                continue
            before_tokens = re.findall(r"[0-9A-Za-zÀ-ỹ]+", seg[:pos].lower())
            prev_word = before_tokens[-1] if before_tokens else ""
            if re.match(r"^khi(?:\b|\s)", after_slice) and prev_word in _KHI_PREV_GUARD:
                continue
            candidates.append(pos)

        if not candidates:
            out.append(seg + delim)
            continue

        chosen: List[int] = []
        last_pos = 0
        for pos in candidates:
            left_w = len(re.findall(r"[0-9A-Za-zÀ-ỹ]+", seg[last_pos:pos]))
            right_w = len(re.findall(r"[0-9A-Za-zÀ-ỹ]+", seg[pos:]))
            if left_w >= min_side_words and right_w >= min_side_words:
                chosen.append(pos)
                last_pos = pos
                if len(chosen) >= 2:
                    break

        if not chosen:
            out.append(seg + delim)
            continue

        rebuilt = []
        prev = 0
        for pos in chosen:
            rebuilt.append(seg[prev:pos].rstrip())
            rebuilt.append(", ")
            prev = pos
            while prev < len(seg) and seg[prev].isspace():
                prev += 1
        rebuilt.append(seg[prev:])
        out.append("".join(rebuilt) + delim)

    return "".join(out)


def preprocess_script_for_tts(
    text: str,
    lexicon: Optional[Dict[str, str]] = None,
    language: Optional[str] = None,
) -> str:
    if not text:
        return ""
    t = normalize_script_tags(text)
    if is_vietnamese_context(t, language):
        t = apply_pronunciation_lexicon(t, lexicon)
        t = normalize_vietnamese_sports_and_text(t)
        t = insert_soft_breath_commas_vi(t)
    else:
        t = parse_inline_pronunciation(t)
    return t
