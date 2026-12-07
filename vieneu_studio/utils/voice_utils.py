"""
Voice processing, preset voice catalog, morphing, blending, and language detection utilities
for VieNeu-TTS v3 Turbo Desktop.
"""
import os
import re
import json
import logging
import numpy as np

PRESET_DISPLAY_PREFIX = "[Preset] "
PRESET_REF_PREFIX = "preset:"
DEFAULT_VIENEU_PRESET_ID = "Minh Đức"

# 23 Giọng Preset chính thức tích hợp sẵn của VieNeu-TTS v3 Turbo
BUILT_IN_VIENEU_PRESETS = [
    {"id": "Minh Đức", "gender": "Nam", "accent": "Bắc", "style": "Tin tức · Đọc báo"},
    {"id": "Minh Triết", "gender": "Nam", "accent": "Nam", "style": "Tin tức · Chuyên nghiệp"},
    {"id": "Minh Quân", "gender": "Nam", "accent": "Bắc", "style": "Tự nhiên · Đa năng"},
    {"id": "Anh Khôi", "gender": "Nam", "accent": "Bắc", "style": "Kể chuyện · Trầm ấm"},
    {"id": "Xuân Vĩnh", "gender": "Nam", "accent": "Bắc", "style": "Tự nhiên · Vững chãi"},
    {"id": "Mạnh Dũng", "gender": "Nam", "accent": "Bắc", "style": "Tự nhiên · Thanh lịch"},
    {"id": "Phạm Tuyên", "gender": "Nam", "accent": "Bắc", "style": "Tự nhiên · Sâu lắng"},
    {"id": "Thanh Bình", "gender": "Nam", "accent": "Bắc", "style": "Kể chuyện · Nhẹ nhàng"},
    {"id": "Quang Sơn", "gender": "Nam", "accent": "Trung", "style": "Tự nhiên · Chân thành"},
    {"id": "Adam", "gender": "Nam", "accent": "Nam", "style": "Tự nhiên · Trầm mạnh"},
    {"id": "Thái Sơn", "gender": "Nam", "accent": "Nam", "style": "Kể chuyện · Ấm áp"},
    {"id": "Đức Trí", "gender": "Nam", "accent": "Nam", "style": "Kể chuyện · Hào sảng"},
    {"id": "Mai Anh", "gender": "Nữ", "accent": "Bắc", "style": "Tin tức · Rõ nét"},
    {"id": "Thùy Dung", "gender": "Nữ", "accent": "Nam", "style": "Tin tức · Truyền cảm"},
    {"id": "Ngọc Huyền", "gender": "Nữ", "accent": "Bắc", "style": "Tự nhiên · Truyền cảm"},
    {"id": "Đoan Trang", "gender": "Nữ", "accent": "Bắc", "style": "Tự nhiên · Dịu dàng"},
    {"id": "Ngọc Linh", "gender": "Nữ", "accent": "Bắc", "style": "Kể chuyện · Ngọt ngào"},
    {"id": "Quỳnh Anh", "gender": "Nữ", "accent": "Bắc", "style": "Kể chuyện · Mượt mà"},
    {"id": "Trúc Ly", "gender": "Nữ", "accent": "Bắc", "style": "Tự nhiên · Thanh thoát"},
    {"id": "Ngọc Trân", "gender": "Nữ", "accent": "Trung", "style": "Tự nhiên · Êm dịu"},
    {"id": "Kim Thanh", "gender": "Nữ", "accent": "Nam", "style": "Kể chuyện · Ngọt ngào"},
    {"id": "Mỹ Duyên", "gender": "Nữ", "accent": "Nam", "style": "Kể chuyện · Truyền cảm"},
    {"id": "Thục Đoan", "gender": "Nữ", "accent": "Nam", "style": "Kể chuyện · Ấm áp"},
]

_DYNAMIC_SERVER_PRESETS = []


def set_server_preset_voices(presets_meta):
    """Cập nhật danh sách preset voices trực tiếp từ endpoint /health hoặc /preset_voices."""
    global _DYNAMIC_SERVER_PRESETS
    if not isinstance(presets_meta, list):
        return
    cleaned = []
    seen = set()
    for item in presets_meta:
        if not isinstance(item, dict):
            continue
        vid = str(item.get("id") or "").strip()
        if not vid or vid in seen:
            continue
        seen.add(vid)
        cleaned.append(dict(item))
    if cleaned:
        _DYNAMIC_SERVER_PRESETS = cleaned


def get_preset_voice_entries() -> list:
    if _DYNAMIC_SERVER_PRESETS:
        builtin_map = {e["id"]: e for e in BUILT_IN_VIENEU_PRESETS}
        merged = []
        for item in _DYNAMIC_SERVER_PRESETS:
            vid = item["id"]
            base = dict(builtin_map.get(vid, {}))
            merged.append({
                "id": vid,
                "gender": item.get("gender") or base.get("gender") or "",
                "accent": base.get("accent") or "",
                "style": base.get("style") or item.get("description") or item.get("label") or "",
                "label": item.get("label") or vid,
            })
        return merged
    return [dict(e) for e in BUILT_IN_VIENEU_PRESETS]


def format_preset_display_name(voice_entry_or_id) -> str:
    if isinstance(voice_entry_or_id, dict):
        vid = str(voice_entry_or_id.get("id") or "").strip()
        parts = [p for p in (voice_entry_or_id.get("gender", ""), voice_entry_or_id.get("accent", ""), voice_entry_or_id.get("style", "")) if p]
        if not parts and voice_entry_or_id.get("label") and voice_entry_or_id["label"] != vid:
            return f"{PRESET_DISPLAY_PREFIX}{voice_entry_or_id['label']}"
        return f"{PRESET_DISPLAY_PREFIX}{vid} ({' · '.join(parts)})" if parts else f"{PRESET_DISPLAY_PREFIX}{vid}"

    raw = str(voice_entry_or_id or "").strip()
    if raw.startswith(PRESET_DISPLAY_PREFIX):
        return raw
    if raw.startswith(PRESET_REF_PREFIX):
        raw = raw[len(PRESET_REF_PREFIX):].strip()
    for entry in get_preset_voice_entries():
        if entry["id"].lower() == raw.lower():
            return format_preset_display_name(entry)
    return f"{PRESET_DISPLAY_PREFIX}{raw}" if raw else format_preset_display_name(DEFAULT_VIENEU_PRESET_ID)


def get_known_preset_ids() -> set:
    return {e["id"] for e in get_preset_voice_entries()} | {e["id"] for e in BUILT_IN_VIENEU_PRESETS}


def is_preset_voice(voice_name_or_ref: str) -> bool:
    s = (voice_name_or_ref or "").strip()
    if not s:
        return False
    if s.startswith(PRESET_DISPLAY_PREFIX) or s.startswith(PRESET_REF_PREFIX):
        return True
    return s in get_known_preset_ids()


def parse_preset_voice_id(voice_name_or_ref: str) -> str:
    s = (voice_name_or_ref or "").strip()
    if not s:
        return DEFAULT_VIENEU_PRESET_ID
    if s.startswith(PRESET_REF_PREFIX):
        s = s[len(PRESET_REF_PREFIX):].strip()
    if s.startswith(PRESET_DISPLAY_PREFIX):
        s = s[len(PRESET_DISPLAY_PREFIX):].strip()
    known = sorted(get_known_preset_ids(), key=len, reverse=True)
    for vid in known:
        if s == vid or s.startswith(f"{vid} (") or s.startswith(f"{vid} -") or s.lower() == vid.lower():
            return vid
    if " (" in s:
        s = s.split(" (", 1)[0].strip()
    return s or DEFAULT_VIENEU_PRESET_ID


def make_preset_prompt_ref(voice_name_or_ref: str) -> str:
    return f"{PRESET_REF_PREFIX}{parse_preset_voice_id(voice_name_or_ref)}"


def is_vieneu_voice_prompt(prompt_obj) -> bool:
    return isinstance(prompt_obj, dict) and prompt_obj.get("format") == "vieneu_v3_voice" and prompt_obj.get("speaker_emb") is not None


def is_legacy_omnivoice_prompt(prompt_obj) -> bool:
    return hasattr(prompt_obj, "ref_audio_tokens") or (isinstance(prompt_obj, dict) and "ref_audio_tokens" in prompt_obj)


def get_combined_voice_choices(custom_voices: list = None) -> list:
    """Trả về danh sách giọng hiển thị: 23+ giọng Preset VieNeu trước, sau đó đến giọng Clone .pt của người dùng."""
    preset_items = [format_preset_display_name(e) for e in get_preset_voice_entries()]
    seen = set(preset_items)
    combined = list(preset_items)
    for cv in (custom_voices or []):
        cv_s = str(cv or "").strip()
        if cv_s and cv_s not in seen:
            seen.add(cv_s)
            combined.append(cv_s)
    return combined


# Preset Sampling Phong cách VieNeu-TTS v3 Turbo (Temperature / Top-P / Top-K / RepPenalty)
VIENEU_SAMPLING_PRESETS = {
    "football_news": {
        "name": "⚽ Bản tin Bóng đá / Thời sự (Sắc nét · Chuẩn tên riêng)",
        "temperature": 0.82, "top_p": 0.95, "top_k": 28, "repetition_penalty": 1.18,
    },
    "storytelling": {
        "name": "🎙️ Kể chuyện / Tự sự truyền cảm (Cân bằng chuẩn VieNeu)",
        "temperature": 0.80, "top_p": 0.95, "top_k": 25, "repetition_penalty": 1.20,
    },
    "expressive": {
        "name": "🔥 Cao trào / Giàu cảm xúc (Kịch tính · Linh hoạt)",
        "temperature": 0.92, "top_p": 0.96, "top_k": 35, "repetition_penalty": 1.18,
    },
    "documentary": {
        "name": "📖 Đọc sách / Phóng sự ổn định (Ít biến thiên)",
        "temperature": 0.62, "top_p": 0.88, "top_k": 18, "repetition_penalty": 1.25,
    },
}

EMOTION_INSTRUCT_MAP = {
    "storytelling": {"name": "✨ Tự nhiên & Truyền cảm (Storytelling)", "instruct": "moderate pitch"},
    "broadcast_mc": {"name": "🎙️ MC / Phát thanh viên (Broadcast MC)", "instruct": "moderate pitch"},
    "podcast_warm": {"name": "☕ Podcast Trầm ấm (Warm Podcast)", "instruct": "low pitch"},
    "inspiring": {"name": "🔥 Hào hứng & Kịch tính (Inspiring)", "instruct": "high pitch"},
    "whisper": {"name": "🌙 Tâm tình Nhẹ nhàng (Gentle)", "instruct": "whisper"},
    "pure": {"name": "🌿 Thuần khiết (Pure Reference)", "instruct": ""},
}

VALID_OMNIVOICE_INSTRUCTS = {
    'american accent', 'australian accent', 'british accent', 'canadian accent',
    'child', 'chinese accent', 'elderly', 'female', 'high pitch', 'indian accent',
    'japanese accent', 'korean accent', 'low pitch', 'male', 'middle-aged',
    'moderate pitch', 'portuguese accent', 'russian accent', 'teenager',
    'very high pitch', 'very low pitch', 'whisper', 'young adult',
}

_CLONE_BLOCKED_METADATA_INSTRUCTS = set(VALID_OMNIVOICE_INSTRUCTS)


def sanitize_instruct_input(instruct_str):
    if not instruct_str or not isinstance(instruct_str, str):
        return ""
    items = [x.strip().lower() for x in re.split(r'[,，]', instruct_str) if x.strip()]
    valid = [x for x in items if x in VALID_OMNIVOICE_INSTRUCTS]
    return ", ".join(valid)


def filter_clone_metadata_instruct(instruct_str) -> str:
    cleaned = sanitize_instruct_input(instruct_str)
    if not cleaned:
        return ""
    kept = [
        item.strip() for item in cleaned.split(",")
        if item.strip() and item.strip() not in _CLONE_BLOCKED_METADATA_INSTRUCTS
    ]
    return ", ".join(kept)


def morph_audio(waveform_np: np.ndarray, sr: int, pitch_steps: float = 0.0, formant_ratio: float = 1.0) -> np.ndarray:
    if pitch_steps == 0.0 and formant_ratio == 1.0:
        return waveform_np
    import torch
    try:
        import torchaudio.functional as taf
    except ImportError:
        return waveform_np
    tensor = torch.from_numpy(waveform_np.astype(np.float32) / 32767.0) if waveform_np.dtype == np.int16 else torch.from_numpy(waveform_np.astype(np.float32))
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if abs(formant_ratio - 1.0) > 0.01:
        orig_len = tensor.shape[-1]
        target_sr = max(8000, int(sr / formant_ratio))
        resampled = taf.resample(tensor, sr, target_sr)
        shifted = taf.pitch_shift(resampled, target_sr, n_steps=-12.0 * np.log2(formant_ratio))
        tensor = taf.resample(shifted, target_sr, sr)
        if tensor.shape[-1] > orig_len:
            tensor = tensor[..., :orig_len]
        elif tensor.shape[-1] < orig_len:
            tensor = torch.cat([tensor, torch.zeros((tensor.shape[0], orig_len - tensor.shape[-1]), dtype=tensor.dtype)], dim=-1)
    if abs(pitch_steps) > 0.05:
        tensor = taf.pitch_shift(tensor, sr, n_steps=pitch_steps)
    out_np = np.clip(tensor.squeeze().numpy(), -1.0, 1.0)
    return (out_np * 32767).astype(np.int16)


def blend_prompts(p_a, p_b, ratio_a: float = 0.5):
    """
    Hỗ trợ lai trộn cả profile VieNeu-TTS v3 Turbo (blend speaker_emb + giữ codes giọng chủ đạo)
    lẫn định dạng VoiceClonePrompt cũ nếu có.
    """
    import torch
    ratio_a = max(0.1, min(0.9, float(ratio_a)))

    if is_vieneu_voice_prompt(p_a) and is_vieneu_voice_prompt(p_b):
        emb_a = p_a["speaker_emb"].detach().cpu().float() if isinstance(p_a["speaker_emb"], torch.Tensor) else torch.tensor(p_a["speaker_emb"], dtype=torch.float32)
        emb_b = p_b["speaker_emb"].detach().cpu().float() if isinstance(p_b["speaker_emb"], torch.Tensor) else torch.tensor(p_b["speaker_emb"], dtype=torch.float32)
        blended_emb = torch.nn.functional.normalize(ratio_a * emb_a + (1.0 - ratio_a) * emb_b, dim=-1)
        dom = p_a if ratio_a >= 0.5 else p_b
        return {
            "format": "vieneu_v3_voice",
            "engine": "vieneu-v3-turbo",
            "voice_name": f"Mix_{round(ratio_a * 100)}_{round((1 - ratio_a) * 100)}",
            "speaker_emb": blended_emb,
            "codes": dom.get("codes"),
            "ref_text": f"{(p_a.get('ref_text') or '').strip()} {(p_b.get('ref_text') or '').strip()}".strip(),
            "ref_rms": float(ratio_a * float(p_a.get("ref_rms", 0.08)) + (1.0 - ratio_a) * float(p_b.get("ref_rms", 0.08))),
            "sampling_rate": int(dom.get("sampling_rate", 48000) or 48000),
        }

    if is_legacy_omnivoice_prompt(p_a) and is_legacy_omnivoice_prompt(p_b):
        from vieneu_studio.models.config import VoiceClonePrompt
        tok_a, tok_b = p_a.ref_audio_tokens, p_b.ref_audio_tokens
        txt_a, txt_b = (getattr(p_a, "ref_text", "") or "").strip(), (getattr(p_b, "ref_text", "") or "").strip()
        if ratio_a >= 0.5:
            sec_tok, sec_txt, dom_tok, dom_txt, dom_ratio = tok_b, txt_b, tok_a, txt_a, ratio_a
        else:
            sec_tok, sec_txt, dom_tok, dom_txt, dom_ratio = tok_a, txt_a, tok_b, txt_b, 1.0 - ratio_a
        if dom_ratio >= 0.70 and (sec_tok.size(-1) + 2 * dom_tok.size(-1)) <= 450:
            tokens = torch.cat([sec_tok, dom_tok, dom_tok], dim=-1)
            merged_text = " ".join([p for p in (sec_txt, dom_txt, dom_txt) if p]).strip() or "Xin chào"
        else:
            tokens = torch.cat([sec_tok, dom_tok], dim=-1)
            merged_text = " ".join([p for p in (sec_txt, dom_txt) if p]).strip() or "Xin chào"
        merged_rms = float(ratio_a * getattr(p_a, "ref_rms", 0.1) + (1.0 - ratio_a) * getattr(p_b, "ref_rms", 0.1))
        return VoiceClonePrompt(ref_audio_tokens=tokens, ref_text=merged_text, ref_rms=merged_rms)

    raise ValueError("Hai giọng được chọn để lai ghép không cùng định dạng VieNeu (.pt)!")


def detect_text_language(text: str) -> str:
    if not text or not isinstance(text, str):
        return "vi"
    t = text.strip()
    if not t:
        return "vi"
    if re.search(r'[\u3040-\u309f\u30a0-\u30ff]', t):
        return "ja"
    if re.search(r'[\uac00-\ud7af\u1100-\u11ff]', t):
        return "ko"
    if re.search(r'[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]', t):
        return "vi"
    if re.search(r'[\u4e00-\u9fff]', t):
        return "zh"
    return "en"


_VOICE_LANG_CACHE = {}
_VOICE_PROMPT_CACHE = {}


def load_voice_prompt_cached(pt_path: str):
    if not pt_path or not os.path.exists(pt_path):
        return None
    try:
        mtime = os.path.getmtime(pt_path)
        if pt_path in _VOICE_PROMPT_CACHE:
            cached_mtime, cached_obj = _VOICE_PROMPT_CACHE[pt_path]
            if cached_mtime == mtime:
                return cached_obj
        from vieneu_studio.models.config import VoiceClonePrompt  # noqa: F401
        import torch
        prompt = torch.load(pt_path, map_location="cpu", weights_only=False)
        _VOICE_PROMPT_CACHE[pt_path] = (mtime, prompt)
        return prompt
    except Exception as e:
        logging.debug(f"Failed to load voice prompt from {pt_path}: {e}")
        return None


def detect_voice_language(voice_name: str, voices_dir: str = None) -> tuple:
    if not voice_name:
        return ("vi", "🇻🇳 Tiếng Việt")
    if is_preset_voice(voice_name):
        return ("vi", "🇻🇳 Tiếng Việt (Preset)")
    if voice_name in _VOICE_LANG_CACHE:
        return _VOICE_LANG_CACHE[voice_name]
    if voices_dir is None:
        voices_dir = os.path.join("user_data", "vieneu", "voices")

    LANG_DISPLAY = {
        "vi": "🇻🇳 Tiếng Việt", "ja": "🇯🇵 Tiếng Nhật",
        "ko": "🇰🇷 Tiếng Hàn", "zh": "🇨🇳 Tiếng Trung", "en": "🇬🇧 Tiếng Anh",
    }
    detected_code = None

    json_path = os.path.join(voices_dir, f"{voice_name}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                code = meta.get("target_language") or meta.get("language")
                if code:
                    c_low = str(code).lower()
                    if "nhat" in c_low or "ja" in c_low or "jp" in c_low: detected_code = "ja"
                    elif "han" in c_low or "ko" in c_low or "kr" in c_low: detected_code = "ko"
                    elif "trung" in c_low or "zh" in c_low or "cn" in c_low: detected_code = "zh"
                    elif "anh" in c_low or "en" in c_low: detected_code = "en"
                    elif "viet" in c_low or "vi" in c_low: detected_code = "vi"
        except Exception:
            pass

    if not detected_code:
        pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
        p = load_voice_prompt_cached(pt_path)
        if p is not None:
            ref_txt = p.get("ref_text", "") if isinstance(p, dict) else getattr(p, "ref_text", "")
            if ref_txt:
                detected_code = detect_text_language(ref_txt)

    if not detected_code:
        nm = voice_name.lower()
        if any(k in nm for k in ["nhat", "japan", "jp", "japanese"]): detected_code = "ja"
        elif any(k in nm for k in ["han", "korea", "ko", "kr"]): detected_code = "ko"
        elif any(k in nm for k in ["trung", "china", "cn", "chinese"]): detected_code = "zh"
        elif any(k in nm for k in ["anh", "eng", "english", "global", "us", "uk"]): detected_code = "en"
        else: detected_code = "vi"

    detected_code = detected_code or "vi"
    display = LANG_DISPLAY.get(detected_code, f"🌐 {detected_code.upper()}")
    _VOICE_LANG_CACHE[voice_name] = (detected_code, display)
    return (detected_code, display)


MIX_LANGUAGE_PRESETS = {
    "vi": [
        ("🎙️ BLV Tin Nóng Bóng Đá (Chuẩn 5-8s VieNeu)", "Không thể tin nổi! Ngay tại phút bù giờ cuối cùng, cú sút sấm sét đã xoay chuyển hoàn toàn cục diện bảng xếp hạng đêm nay!"),
        ("⚽ Bản tin Song ngữ Anh-Việt (Chuẩn 5-8s)", "Trận derby thành London giữa Arsenal và Tottenham tại Emirates đã khép lại với tỷ số 1-1 đầy kịch tính."),
        ("📰 Tin tức / Thời sự (Rõ ràng & Dứt khoát)", "Bản tin hôm nay cập nhật những diễn biến mới nhất cùng các phân tích chuyên sâu và số liệu đáng chú ý trên toàn cầu."),
        ("📖 Audiobook / Kể chuyện", "Đêm đã về khuya, ánh trăng nghiêng bóng qua song cửa, sương mờ buông phủ khắp lối đi nhỏ."),
    ],
    "en": [
        ("⚽ Football Commentary (3-8s)", "Arsenal and Manchester City delivered an unforgettable Champions League clash under the bright lights of the Emirates."),
        ("📖 Audiobook Narration", "The midnight rain fell softly against the windowpane, bringing a quiet stillness to the ancient library."),
        ("📰 Knowledge / Documentary", "Science and human curiosity continue to reshape our understanding of the universe and our place within it."),
    ],
    "ja": [
        ("📖 Tự sự", "夜が静かに更けていく中、窓辺の月明かりが部屋を優しく照らし、遠くから風の音が聞こえてきます。"),
    ],
    "ko": [
        ("📖 Tự sự", "밤이 깊어지자 창가에 비치는 은은한 달빛 아래, 조용히 책장을 넘기며 하루를 차분하게 정리합니다."),
    ],
    "zh": [
        ("📖 Tự sự", "夜色渐深，窗外微风拂过竹林，月光洒在书桌上，带来一份久违的宁静与安详。"),
    ],
}
