#!/usr/bin/env python3
"""
VieNeu-TTS v3 Turbo Core Engine Interface for MCP (Model Context Protocol).
Provides headless, robust APIs for 23+ Built-in Preset Voices, Voice Cloning (48kHz),
Morphing/Blending, and Speech Synthesis on Cloud GPU (Colab / Kaggle).
"""

import os
import sys
import re
import json
import time
import tempfile
import logging
from types import SimpleNamespace
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import soundfile as sf


class _LazyTorchProxy:
    def __getattr__(self, name):
        import torch as _real_torch
        globals()["torch"] = _real_torch
        return getattr(_real_torch, name)


class _LazyTafProxy:
    def __getattr__(self, name):
        import torchaudio.functional as _real_taf
        globals()["taf"] = _real_taf
        return getattr(_real_taf, name)


torch = _LazyTorchProxy()
taf = _LazyTafProxy()

# Ensure project root is in sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from vieneu_studio.models.config import (  # noqa: F401
    VoiceClonePrompt,
    VieNeuGenerationConfig,
    OmniVoiceGenerationConfig,
)
from vieneu_studio.utils.colab_client import ColabClient, DEFAULT_SAMPLE_RATE
from vieneu_studio.utils.non_verbal import migrate_legacy_user_data
from vieneu_studio.mcp.audio_pcm import to_pcm16
from vieneu_studio.utils.studio_constants import STUDIO_EMOTION_MAP
from vieneu_studio.utils.voice_utils import (
    EMOTION_INSTRUCT_MAP,
    sanitize_instruct_input,
    blend_prompts,
    morph_audio,
    get_preset_voice_entries,
    format_preset_display_name,
    is_preset_voice,
    parse_preset_voice_id,
    make_preset_prompt_ref,
    is_legacy_omnivoice_prompt,
    is_vieneu_voice_prompt,
    DEFAULT_VIENEU_PRESET_ID,
)


def resolve_emotion_to_instruct(emotion: str) -> str:
    """Ánh xạ từ khóa hoặc tên cảm xúc (Việt/Anh) sang mô tả phong cách hợp lệ."""
    if not emotion or not isinstance(emotion, str):
        return ""
    em = emotion.strip().lower()
    for k, v in EMOTION_INSTRUCT_MAP.items():
        if em == k.lower() or em in v.get("name", "").lower():
            return v.get("instruct", "")
    for k, v in STUDIO_EMOTION_MAP.items():
        if em == k.lower() or em in k.lower():
            return v
    return sanitize_instruct_input(emotion)


# ==============================================================================
# 1. PATHS & CONFIGURATION HELPERS
# ==============================================================================

def get_base_dir() -> str:
    return BASE_DIR


def get_user_data_dir() -> str:
    migrate_legacy_user_data(BASE_DIR)
    p = os.path.join(BASE_DIR, "user_data", "vieneu")
    os.makedirs(p, exist_ok=True)
    return p


def get_voices_dir() -> str:
    p = os.path.join(get_user_data_dir(), "voices")
    os.makedirs(p, exist_ok=True)
    return p


def get_outputs_dir() -> str:
    p = os.path.join(get_user_data_dir(), "outputs")
    os.makedirs(p, exist_ok=True)
    return p


def get_previews_dir() -> str:
    p = os.path.join(get_user_data_dir(), "previews")
    os.makedirs(p, exist_ok=True)
    return p


def get_config_path() -> str:
    return os.path.join(get_user_data_dir(), "config.json")


def load_config() -> dict:
    cfg_p = get_config_path()
    if os.path.exists(cfg_p):
        try:
            with open(cfg_p, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception as e:
            logging.warning(f"Failed to read config.json: {e}")
    return {
        "default_steps": 64,
        "temperature": 0.80,
        "top_p": 0.95,
        "top_k": 25,
        "repetition_penalty": 1.20,
        "default_preset_voice": DEFAULT_VIENEU_PRESET_ID,
        "colab_url": "",
    }


def save_config(cfg: dict):
    cfg_p = get_config_path()
    try:
        with open(cfg_p, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logging.error(f"Failed to write config.json: {e}")


def get_colab_client(override_url: str = "") -> ColabClient:
    if override_url and override_url.strip():
        return ColabClient(override_url.strip())
    cfg = load_config()
    url = cfg.get("colab_url", "").strip()
    return ColabClient(url)


# ==============================================================================
# 2. LANGUAGE DETECTION & VOICE PROMPT RESOLUTION
# ==============================================================================

def detect_text_language(text: str) -> str:
    """Detect language code (ja, ko, vi, zh, en) from text."""
    if not text or not isinstance(text, str):
        return "vi"
    t = text.strip()
    if not t:
        return "vi"
    if re.search(r'[\u3040-\u309f\u30a0-\u30ff]', t):
        return "ja"
    if re.search(r'[\uac00-\ud7af\u1100-\u11ff]', t):
        return "ko"
    vi_pattern = (
        r'[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộ'
        r'ơờớởỡợùúủũụưừứửữựỳýỷỹỵđ'
        r'ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘ'
        r'ƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]'
    )
    if re.search(vi_pattern, t):
        return "vi"
    if re.search(r'[\u4e00-\u9fff]', t):
        return "zh"
    return "en"


_VOICE_LANG_CACHE: Dict[str, Tuple[str, str]] = {}


def detect_voice_language(voice_name: str) -> Tuple[str, str]:
    """Detect language of a voice profile or VieNeu preset (returns code, display_name)."""
    if not voice_name:
        return ("vi", "🇻🇳 Tiếng Việt")
    if is_preset_voice(voice_name):
        return ("vi", "🇻🇳 Tiếng Việt (Preset)")
    if voice_name in _VOICE_LANG_CACHE:
        return _VOICE_LANG_CACHE[voice_name]

    voices_dir = get_voices_dir()
    LANG_DISPLAY = {
        "vi": "🇻🇳 Tiếng Việt",
        "ja": "🇯🇵 Tiếng Nhật",
        "ko": "🇰🇷 Tiếng Hàn",
        "zh": "🇨🇳 Tiếng Trung",
        "en": "🇬🇧 Tiếng Anh",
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
                    if any(k in c_low for k in ["nhat", "ja", "jp"]):
                        detected_code = "ja"
                    elif any(k in c_low for k in ["han", "ko", "kr"]):
                        detected_code = "ko"
                    elif any(k in c_low for k in ["trung", "zh", "cn"]):
                        detected_code = "zh"
                    elif any(k in c_low for k in ["anh", "en"]):
                        detected_code = "en"
                    elif any(k in c_low for k in ["viet", "vi"]):
                        detected_code = "vi"
        except Exception:
            pass

    if not detected_code:
        pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
        if os.path.exists(pt_path):
            try:
                p = torch.load(pt_path, map_location="cpu", weights_only=False)
                ref_txt = p.get("ref_text", "") if isinstance(p, dict) else getattr(p, "ref_text", "")
                if ref_txt:
                    detected_code = detect_text_language(str(ref_txt))
            except Exception:
                pass

    if not detected_code:
        nm = voice_name.lower()
        if any(k in nm for k in ["nhat", "japan", "jp", "japanese"]):
            detected_code = "ja"
        elif any(k in nm for k in ["han", "korea", "ko", "kr"]):
            detected_code = "ko"
        elif any(k in nm for k in ["trung", "china", "cn", "chinese"]):
            detected_code = "zh"
        elif any(k in nm for k in ["anh", "eng", "english", "global", "us", "uk"]):
            detected_code = "en"
        else:
            detected_code = "vi"

    detected_code = detected_code or "vi"
    disp = LANG_DISPLAY.get(detected_code, f"🌐 {detected_code.upper()}")
    _VOICE_LANG_CACHE[voice_name] = (detected_code, disp)
    return (detected_code, disp)


DEFAULT_CALIBRATION_PRESETS = {
    "vi": "Trí tuệ nhân tạo VieNeu tái tạo giọng nói tự nhiên, mượt mà ở chuẩn 48kHz và giữ trọn vẹn cảm xúc người nói.",
    "ja": "人生は川の流れのように、静かに時を刻んでいきます。心の平安こそが真の幸福です。",
    "ko": "인생은 흐르는 강물과 같아서, 고요한 마음으로 바라볼 때 비로소 삶의 깊은 지혜를 얻게 됩니다.",
    "zh": "人生如逆旅，我亦是行人。唯有内心平静坦然，方能领悟生命真正的从容与智慧。",
    "en": "Every journey begins with a single step, and true wisdom comes from quiet reflection and inner peace.",
}


def _resolve_voice_prompt_for_mcp(
    voice_name: str,
    voices_dir: Optional[str] = None,
    allow_preset: bool = True,
) -> Tuple[Any, str, Optional[str]]:
    """
    Nạp Preset VieNeu ('[Preset] Minh Đức ...' / 'preset:Minh Đức' / 'Minh Đức')
    hoặc file .pt VieNeu từ user_data. Trả về (prompt_or_ref, preset_id, error_msg).
    """
    vn = (voice_name or "").strip()
    if not vn:
        return (None, "", "Tên giọng đọc (voice_name) không được để trống.")

    if is_preset_voice(vn):
        if not allow_preset:
            return (
                None,
                "",
                "Chức năng Lai trộn 2 giọng yêu cầu 2 file giọng clone (.pt) đã lưu trong Thư viện, chưa hỗ trợ lai trực tiếp 2 Preset.",
            )
        pid = parse_preset_voice_id(vn)
        return (make_preset_prompt_ref(pid), pid, None)

    vdir = voices_dir or get_voices_dir()
    pt_path = os.path.join(vdir, f"{vn}.pt")
    if not os.path.exists(pt_path):
        return (
            None,
            "",
            f"Không tìm thấy voice profile '{vn}'. Hãy gọi `list_voices` để xem 23+ giọng Preset VieNeu và danh sách giọng .pt.",
        )

    try:
        prompt = torch.load(pt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        return (None, "", f"Không thể đọc file vector giọng '{vn}.pt': {e}")

    if is_legacy_omnivoice_prompt(prompt):
        return (
            None,
            "",
            f"Voice '{vn}' thuộc định dạng OmniVoice 24kHz cũ, không tương thích với VieNeu-TTS v3 Turbo 48kHz. "
            "Hãy chọn một giọng Preset (ví dụ '[Preset] Minh Đức (Nam · Bắc · Tin tức · Đọc báo)') hoặc tạo lại bằng `create_voice_standard` từ clip 3-8s!",
        )

    return (prompt, "", None)


# ==============================================================================
# 3. SRT TIMELINE HELPERS
# ==============================================================================

def parse_srt_content(srt_text: str) -> List[Any]:
    """Phân tích nội dung phụ đề SRT thành danh sách block chuẩn có .index, .start, .end, .text."""
    blocks = []
    if not srt_text or not isinstance(srt_text, str):
        return blocks
    normalized = srt_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    ts_re = re.compile(r"(\d+):(\d+):(\d+)[,\.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,\.](\d+)")
    seq = 1
    for raw_block in re.split(r"\n{2,}", normalized):
        lines = [ln.strip() for ln in raw_block.split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = -1
        ts_match = None
        for idx_l in range(min(2, len(lines))):
            m = ts_re.search(lines[idx_l])
            if m:
                ts_idx = idx_l
                ts_match = m
                break
        if ts_match is None or ts_idx + 1 >= len(lines):
            continue
        try:
            blk_index = int(lines[0]) if ts_idx > 0 and lines[0].isdigit() else seq
        except Exception:
            blk_index = seq
        sh, sm, ss, sms, eh, em, es, ems = map(int, ts_match.groups())
        start_sec = sh * 3600 + sm * 60 + ss + sms / 1000.0
        end_sec = eh * 3600 + em * 60 + es + ems / 1000.0
        text_content = " ".join(lines[ts_idx + 1 :]).strip()
        if not text_content:
            continue
        blocks.append(
            SimpleNamespace(
                index=blk_index,
                start=start_sec,
                end=max(start_sec + 0.1, end_sec),
                text=text_content,
            )
        )
        seq += 1
    return blocks


def render_srt_audio_timeline(
    blocks: list,
    results: list,
    default_sr: int = DEFAULT_SAMPLE_RATE,
) -> Tuple[np.ndarray, int]:
    """Ghép các đoạn audio SRT vào đúng mốc thời gian timeline (48kHz PCM16)."""
    if not blocks:
        return np.array([], dtype=np.int16), default_sr

    sr = default_sr
    for item in results:
        if isinstance(item, tuple) and len(item) >= 2 and item[1]:
            sr = int(item[1])
            break

    total_duration = max(float(getattr(b, "end", 0.0)) for b in blocks)
    final_audio = np.zeros(max(1, int(total_duration * sr)), dtype=np.float32)

    for idx, blk in enumerate(blocks):
        if idx >= len(results):
            break
        arr, cur_sr = results[idx]
        if len(arr) == 0:
            continue
        if len(arr.shape) > 1:
            arr = arr.squeeze()
        arr_f = arr.astype(np.float32) / 32768.0 if arr.dtype == np.int16 else arr.astype(np.float32)
        if cur_sr and int(cur_sr) != sr:
            sr = int(cur_sr)
        start_idx = max(0, int(float(getattr(blk, "start", 0.0)) * sr))
        end_idx = start_idx + len(arr_f)
        if end_idx > len(final_audio):
            final_audio = np.concatenate([final_audio, np.zeros(end_idx - len(final_audio), dtype=np.float32)])
        final_audio[start_idx:end_idx] += arr_f

    waveform = np.clip(final_audio * 32767.0, -32768, 32767).astype(np.int16)
    return waveform, sr


# ==============================================================================
# 4. CORE API IMPLEMENTATIONS (MCP TOOLS)
# ==============================================================================

def api_list_voices(language_code: Optional[str] = None) -> dict:
    """Liệt kê toàn bộ 23+ giọng Preset VieNeu 48kHz và các voice profile .pt đã clone."""
    voices_dir = get_voices_dir()
    previews_dir = get_previews_dir()
    pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
    try:
        pt_files.sort(key=lambda f: os.path.getmtime(os.path.join(voices_dir, f)), reverse=True)
    except Exception:
        pass

    voices = []
    lang_filter = (language_code or "").strip().lower()

    # 1. Custom cloned .pt files
    for f in pt_files:
        name = os.path.splitext(f)[0]
        code, disp = detect_voice_language(name)
        if lang_filter and lang_filter != "all" and code.lower() != lang_filter:
            continue

        pt_path = os.path.join(voices_dir, f)
        meta_path = os.path.join(voices_dir, f"{name}.json")
        meta = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as jf:
                    meta = json.load(jf)
            except Exception:
                pass

        is_legacy = False
        try:
            obj = torch.load(pt_path, map_location="cpu", weights_only=False)
            is_legacy = is_legacy_omnivoice_prompt(obj)
        except Exception:
            pass

        audio_path = None
        for p in [
            os.path.join(previews_dir, f"{name}.wav"),
            os.path.join(previews_dir, f"{name}.mp3"),
            os.path.join(voices_dir, f"{name}.wav"),
            os.path.join(voices_dir, f"{name}.mp3"),
        ]:
            if os.path.exists(p):
                audio_path = p
                break

        file_size_kb = round(os.path.getsize(pt_path) / 1024, 1) if os.path.exists(pt_path) else 0.0

        voices.append({
            "voice_name": name,
            "is_preset": False,
            "is_legacy": is_legacy,
            "language_code": code,
            "language_display": disp,
            "sample_rate": int(meta.get("sampling_rate", 24000 if is_legacy else DEFAULT_SAMPLE_RATE)),
            "file_size_kb": file_size_kb,
            "audio_path": audio_path,
            "ref_text": meta.get("ref_text", ""),
            "created_at": meta.get("created_at", ""),
            "mix_mode": meta.get("mix_mode", "standard"),
            "instruct": meta.get("instruct", ""),
            "studio_mastering": meta.get("studio_mastering", False),
        })

    # 2. 23+ Built-in VieNeu Preset Voices (bilingual Vi + En)
    if not lang_filter or lang_filter in ("all", "vi", "en"):
        for entry in get_preset_voice_entries():
            disp_name = format_preset_display_name(entry)
            voices.append({
                "voice_name": disp_name,
                "preset_id": entry["id"],
                "prompt_ref": f"preset:{entry['id']}",
                "is_preset": True,
                "is_legacy": False,
                "language_code": "vi",
                "language_display": f"🇻🇳 Tiếng Việt (Preset · {entry.get('accent', 'Bắc')})",
                "gender": entry.get("gender", ""),
                "accent": entry.get("accent", ""),
                "style": entry.get("style", ""),
                "sample_rate": DEFAULT_SAMPLE_RATE,
                "file_size_kb": 0.0,
                "audio_path": None,
                "ref_text": "Giọng Preset tích hợp sẵn trên máy chủ VieNeu-TTS v3 Turbo.",
                "created_at": "Built-in VieNeu v3 Turbo",
                "mix_mode": "preset",
                "instruct": "",
                "studio_mastering": True,
            })

    return {
        "status": "success",
        "engine": "vieneu-v3-turbo",
        "sample_rate": DEFAULT_SAMPLE_RATE,
        "total_voices": len(voices),
        "total_count": len(voices),
        "voices": voices,
    }


def api_get_voice_info(voice_name: str) -> dict:
    """Lấy thông tin chi tiết của một giọng Preset VieNeu hoặc voice profile .pt."""
    if is_preset_voice(voice_name):
        pid = parse_preset_voice_id(voice_name)
        entry = next((e for e in get_preset_voice_entries() if e["id"] == pid), None)
        return {
            "status": "success",
            "voice_name": format_preset_display_name(pid),
            "preset_id": pid,
            "prompt_ref": make_preset_prompt_ref(pid),
            "is_preset": True,
            "is_legacy": False,
            "language_code": "vi",
            "language_display": "🇻🇳 Tiếng Việt (Preset 48kHz)",
            "sample_rate": DEFAULT_SAMPLE_RATE,
            "ref_text": "Giọng Preset tích hợp sẵn trên máy chủ VieNeu-TTS v3 Turbo.",
            "metadata": entry or {"id": pid},
        }

    voices_dir = get_voices_dir()
    pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
    if not os.path.exists(pt_path):
        return {"status": "error", "message": f"Voice profile '{voice_name}' không tồn tại."}

    meta_path = os.path.join(voices_dir, f"{voice_name}.json")
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as jf:
                meta = json.load(jf)
        except Exception:
            pass

    ref_text = ""
    ref_rms = 0.0
    shape_info: Dict[str, Any] = {}
    is_legacy = False
    try:
        p = torch.load(pt_path, map_location="cpu", weights_only=False)
        if is_legacy_omnivoice_prompt(p):
            is_legacy = True
            ref_text = str(getattr(p, "ref_text", "") or "")
            ref_rms = float(getattr(p, "ref_rms", 0.0) or 0.0)
            tokens = getattr(p, "ref_audio_tokens", None)
            if tokens is not None:
                shape_info["ref_audio_tokens"] = list(tokens.shape)
        elif isinstance(p, dict):
            ref_text = str(p.get("ref_text", "") or "")
            ref_rms = float(p.get("ref_rms", 0.0) or 0.0)
            emb = p.get("speaker_emb")
            codes = p.get("codes")
            if emb is not None and hasattr(emb, "shape"):
                shape_info["speaker_emb"] = list(emb.shape)
            if codes is not None and hasattr(codes, "shape"):
                shape_info["codes"] = list(codes.shape)
    except Exception as e:
        return {"status": "error", "message": f"Không thể đọc file .pt: {e}"}

    lang_code, lang_disp = detect_voice_language(voice_name)

    return {
        "status": "success",
        "voice_name": voice_name,
        "is_preset": False,
        "is_legacy": is_legacy,
        "sample_rate": int(meta.get("sampling_rate", 24000 if is_legacy else DEFAULT_SAMPLE_RATE)),
        "language_code": lang_code,
        "language_display": lang_disp,
        "ref_text": ref_text,
        "ref_rms": ref_rms,
        "tensor_shapes": shape_info,
        "metadata": meta,
    }


def api_delete_voice(voice_name: str) -> dict:
    """Xóa hoàn toàn một voice profile (.pt, .json, .wav preview) khỏi Thư Viện Giọng Nói."""
    voice_name = voice_name.strip()
    if not voice_name:
        return {"status": "error", "message": "Tên giọng không được để trống."}
    if is_preset_voice(voice_name):
        return {"status": "error", "message": f"Không thể xóa giọng Preset mặc định '{voice_name}' của hệ thống."}

    voices_dir = get_voices_dir()
    previews_dir = get_previews_dir()

    deleted_files = []
    for ext in [".pt", ".json", ".wav", ".mp3"]:
        vp = os.path.join(voices_dir, f"{voice_name}{ext}")
        if os.path.exists(vp):
            try:
                os.remove(vp)
                deleted_files.append(vp)
            except Exception as e:
                logging.warning(f"Failed to delete {vp}: {e}")
        pp = os.path.join(previews_dir, f"{voice_name}{ext}")
        if os.path.exists(pp):
            try:
                os.remove(pp)
                deleted_files.append(pp)
            except Exception:
                pass

    _VOICE_LANG_CACHE.pop(voice_name, None)

    if not deleted_files:
        return {"status": "error", "message": f"Voice profile '{voice_name}' không tồn tại hoặc đã bị xóa trước đó."}

    return {
        "status": "success",
        "voice_name": voice_name,
        "deleted_files_count": len(deleted_files),
        "message": f"Đã xóa hoàn toàn giọng '{voice_name}' và các file đính kèm ({len(deleted_files)} files).",
    }


def api_rename_voice(old_name: str, new_name: str) -> dict:
    """Đổi tên an toàn một profile giọng, đồng bộ file .pt, .json và file âm thanh xem trước."""
    old_name = old_name.strip()
    new_name = new_name.strip()
    if not old_name:
        return {"status": "error", "message": "Tên giọng cũ không được để trống."}
    if is_preset_voice(old_name):
        return {"status": "error", "message": f"Không thể đổi tên giọng Preset mặc định '{old_name}'."}
    if not new_name:
        return {"status": "error", "message": "Tên giọng mới không được để trống."}
    if old_name == new_name:
        return {"status": "success", "old_name": old_name, "new_name": new_name, "message": "Tên mới trùng tên cũ, không có thay đổi."}

    if re.search(r'[\\/:*?"<>|]', new_name):
        return {"status": "error", "message": "Tên giọng mới chứa ký tự đặc biệt không hợp lệ."}

    voices_dir = get_voices_dir()
    previews_dir = get_previews_dir()

    old_pt = os.path.join(voices_dir, f"{old_name}.pt")
    if not os.path.exists(old_pt):
        return {"status": "error", "message": f"Voice '{old_name}' không tồn tại."}

    target_pt = os.path.join(voices_dir, f"{new_name}.pt")
    if os.path.exists(target_pt):
        return {"status": "error", "message": f"Voice '{new_name}' đã tồn tại trong thư viện."}

    renamed = []
    for ext in [".pt", ".json", ".wav", ".mp3"]:
        o = os.path.join(voices_dir, f"{old_name}{ext}")
        n = os.path.join(voices_dir, f"{new_name}{ext}")
        if os.path.exists(o):
            try:
                os.rename(o, n)
                renamed.append(ext)
            except Exception as e:
                return {"status": "error", "message": f"Lỗi đổi tên file {ext}: {e}"}

        po = os.path.join(previews_dir, f"{old_name}{ext}")
        pn = os.path.join(previews_dir, f"{new_name}{ext}")
        if os.path.exists(po):
            try:
                os.rename(po, pn)
            except Exception:
                pass

    json_path = os.path.join(voices_dir, f"{new_name}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["voice_name"] = new_name
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    _VOICE_LANG_CACHE.pop(old_name, None)
    return {
        "status": "success",
        "old_name": old_name,
        "new_name": new_name,
        "renamed_extensions": renamed,
        "message": f"Đã đổi tên thành công từ '{old_name}' sang '{new_name}'.",
    }


def api_export_voices_zip(voice_names: Optional[List[str]] = None, output_zip_path: Optional[str] = None) -> dict:
    """Đóng gói xuất khẩu danh sách giọng clone thành file sao lưu .zip chuẩn (gồm .pt, .json và .wav)."""
    import zipfile
    voices_dir = get_voices_dir()
    previews_dir = get_previews_dir()
    outputs_dir = get_outputs_dir()

    if not voice_names:
        pt_files = [f[:-3] for f in os.listdir(voices_dir) if f.endswith(".pt")]
        voice_names = pt_files
    else:
        voice_names = [v for v in voice_names if not is_preset_voice(v)]

    if not voice_names:
        return {"status": "error", "message": "Không có giọng clone (.pt) nào trong thư viện để xuất sao lưu."}

    if not output_zip_path or not output_zip_path.strip():
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_zip_path = os.path.join(outputs_dir, f"vieneu_voice_library_backup_{ts}.zip")

    os.makedirs(os.path.dirname(os.path.abspath(output_zip_path)), exist_ok=True)

    exported_count = 0
    try:
        with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for v in voice_names:
                v = v.strip()
                pt = os.path.join(voices_dir, f"{v}.pt")
                if os.path.exists(pt):
                    zf.write(pt, arcname=f"{v}.pt")
                    exported_count += 1
                js = os.path.join(voices_dir, f"{v}.json")
                if os.path.exists(js):
                    zf.write(js, arcname=f"{v}.json")
                for p in [os.path.join(previews_dir, f"{v}.wav"), os.path.join(voices_dir, f"{v}.wav")]:
                    if os.path.exists(p):
                        zf.write(p, arcname=f"{v}.wav")
                        break
        return {
            "status": "success",
            "exported_count": exported_count,
            "output_zip_path": output_zip_path,
            "message": f"Đã xuất thành công {exported_count} profile giọng vào file zip: {output_zip_path}",
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi đóng gói file zip: {e}"}


def api_import_voices(file_path: str) -> dict:
    """Nhập (import) profile giọng từ file .zip sao lưu hoặc file vector .pt vào Thư Viện Giọng Nói."""
    import zipfile
    import shutil

    if not file_path or not os.path.exists(file_path):
        return {"status": "error", "message": f"File nguồn không tồn tại: '{file_path}'"}

    voices_dir = get_voices_dir()
    os.makedirs(voices_dir, exist_ok=True)
    imported_voices = []

    if file_path.lower().endswith(".zip"):
        try:
            count = 0
            with zipfile.ZipFile(file_path, "r") as zf:
                for name in zf.namelist():
                    lower_name = name.lower()
                    if lower_name.endswith(".pt") or lower_name.endswith(".json") or lower_name.endswith(".wav"):
                        base_name = os.path.basename(name)
                        if base_name:
                            zf.extract(name, voices_dir)
                            if name != base_name:
                                extracted = os.path.join(voices_dir, name)
                                target = os.path.join(voices_dir, base_name)
                                shutil.move(extracted, target)
                            if base_name.endswith(".pt"):
                                v_name = base_name[:-3]
                                imported_voices.append(v_name)
                                count += 1
            return {
                "status": "success",
                "imported_count": count,
                "imported_voices": imported_voices,
                "message": f"Đã nhập thành công {count} profile giọng từ file zip.",
            }
        except Exception as e:
            return {"status": "error", "message": f"Lỗi giải nén zip: {e}"}

    elif file_path.lower().endswith(".pt"):
        try:
            base_name = os.path.basename(file_path)
            target_pt = os.path.join(voices_dir, base_name)
            shutil.copy2(file_path, target_pt)
            v_name = base_name[:-3]
            src_json = os.path.splitext(file_path)[0] + ".json"
            if os.path.exists(src_json):
                shutil.copy2(src_json, os.path.join(voices_dir, f"{v_name}.json"))
            src_wav = os.path.splitext(file_path)[0] + ".wav"
            if os.path.exists(src_wav):
                shutil.copy2(src_wav, os.path.join(voices_dir, f"{v_name}.wav"))
            imported_voices.append(v_name)
            return {
                "status": "success",
                "imported_count": 1,
                "imported_voices": imported_voices,
                "message": f"Đã nhập thành công profile giọng '{v_name}'.",
            }
        except Exception as e:
            return {"status": "error", "message": f"Lỗi sao chép file .pt: {e}"}

    return {"status": "error", "message": "Chỉ hỗ trợ file .pt hoặc file gói nén .zip."}


def api_create_voice_standard(
    voice_name: str,
    audio_file_path: str,
    ref_text: str = "",
    auto_transcribe: bool = True,
    smart_trim: bool = True,
    denoise: bool = True,
    rms_normalize: bool = True,
    studio_mastering: bool = True,
    colab_url: str = "",
) -> dict:
    """Trích xuất speaker embedding VieNeu 48kHz (.pt) từ file audio tham chiếu 3-8 giây."""
    if not os.path.exists(audio_file_path):
        return {"status": "error", "message": f"Không tìm thấy file audio: {audio_file_path}"}

    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa được kết nối. Vui lòng thiết lập colab_url qua tool set_colab_url."}

    voices_dir = get_voices_dir()
    out_pt = os.path.join(voices_dir, f"{voice_name}.pt")
    out_json = os.path.join(voices_dir, f"{voice_name}.json")

    try:
        final_text = ref_text.strip()
        if not final_text and auto_transcribe:
            prep_res = client.smart_prepare_voice(
                audio_file_path,
                ref_text="",
                auto_transcribe=True,
                smart_trim=smart_trim,
                smart_trim_head=smart_trim,
                smart_trim_tail=smart_trim,
                normalize_rms=rms_normalize,
                studio_mastering=studio_mastering,
            )
            final_text = prep_res.get("ref_text", "").strip()

        _, prompt = client.create_voice(
            ref_audio_path=audio_file_path,
            ref_text=final_text,
            voice_name=voice_name,
            smart_trim=smart_trim,
            smart_trim_head=smart_trim,
            smart_trim_tail=smart_trim,
            normalize_rms=rms_normalize,
            studio_mastering=studio_mastering,
            denoise=denoise,
        )

        torch.save(prompt, out_pt)

        lang_code = detect_text_language(final_text or voice_name)
        meta = {
            "voice_name": voice_name,
            "engine": "vieneu-v3-turbo",
            "sampling_rate": DEFAULT_SAMPLE_RATE,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "studio_mastering": bool(studio_mastering),
            "denoise": bool(denoise),
            "language": lang_code,
            "ref_text": final_text,
        }
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, indent=2, ensure_ascii=False)

        _VOICE_LANG_CACHE.pop(voice_name, None)

        return {
            "status": "success",
            "message": f"Đã tạo thành công Voice Profile VieNeu 48kHz: '{voice_name}'",
            "voice_name": voice_name,
            "voice_path": out_pt,
            "sample_rate": DEFAULT_SAMPLE_RATE,
            "detected_language": lang_code,
            "ref_text": final_text,
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi tạo voice profile: {str(e)}"}


def api_cross_lingual_clone(
    new_voice_name: str,
    source_voice_name: str,
    target_language: str,
    calibration_text: str = "",
    speed: float = 1.0,
    guidance_scale: float = 2.0,
    denoise: bool = True,
    colab_url: str = "",
) -> dict:
    """Chuyển thể voice gốc (Preset hoặc .pt VieNeu) sang ngôn ngữ khác."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa được kết nối. Vui lòng cập nhật link qua set_colab_url."}

    prompt_src, preset_id, err_msg = _resolve_voice_prompt_for_mcp(source_voice_name, allow_preset=True)
    if err_msg:
        return {"status": "error", "message": err_msg}

    calib = calibration_text.strip()
    if not calib:
        t_low = target_language.lower()
        if "nhat" in t_low or "ja" in t_low:
            calib = DEFAULT_CALIBRATION_PRESETS["ja"]
        elif "han" in t_low or "ko" in t_low:
            calib = DEFAULT_CALIBRATION_PRESETS["ko"]
        elif "trung" in t_low or "zh" in t_low:
            calib = DEFAULT_CALIBRATION_PRESETS["zh"]
        elif "anh" in t_low or "en" in t_low:
            calib = DEFAULT_CALIBRATION_PRESETS["en"]
        else:
            calib = DEFAULT_CALIBRATION_PRESETS["vi"]

    voices_dir = get_voices_dir()
    tmp_wav = None
    try:
        gen_config = VieNeuGenerationConfig(
            temperature=0.78, top_p=0.95, top_k=25, repetition_penalty=1.20, denoise=denoise
        )
        kwargs = {
            "voice_clone_prompt": prompt_src,
            "generation_config": gen_config,
            "speed": speed,
            "language": target_language if target_language != "Auto" else None,
        }
        if preset_id:
            kwargs["preset_voice"] = preset_id

        audio_np, sr = client.generate(calib, **kwargs)
        if len(audio_np.shape) > 1:
            audio_np = audio_np.squeeze()
        raw_wave = to_pcm16(audio_np)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        sf.write(tmp_wav, raw_wave, sr or DEFAULT_SAMPLE_RATE)

        _, new_prompt = client.create_voice(
            ref_audio_path=tmp_wav,
            ref_text=calib,
            voice_name=new_voice_name,
            smart_trim=False,
            normalize_rms=True,
            studio_mastering=False,
        )

        out_pt = os.path.join(voices_dir, f"{new_voice_name}.pt")
        out_json = os.path.join(voices_dir, f"{new_voice_name}.json")
        torch.save(new_prompt, out_pt)

        meta = {
            "voice_name": new_voice_name,
            "engine": "vieneu-v3-turbo",
            "sampling_rate": int(sr or DEFAULT_SAMPLE_RATE),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "studio_mastering": False,
            "mix_mode": "cross_lingual",
            "source_voice": source_voice_name,
            "target_language": target_language,
            "ref_text": calib,
        }
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, indent=2, ensure_ascii=False)

        _VOICE_LANG_CACHE.pop(new_voice_name, None)
        return {
            "status": "success",
            "message": f"Đã chuyển thể thành công voice '{source_voice_name}' sang '{target_language}' thành profile '{new_voice_name}'",
            "new_voice_name": new_voice_name,
            "target_language": target_language,
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi Cross-lingual: {str(e)}"}
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass


def api_mix_voice_morph(
    new_voice_name: str,
    source_voice_name: str,
    pitch_steps: float = 0.0,
    formant_ratio: float = 1.0,
    instruct: str = "",
    speed: float = 1.0,
    calibration_text: str = "",
    colab_url: str = "",
) -> dict:
    """Biến thể 1 giọng (Mode 1: Voice Morphing) với Pitch, Formant trên VieNeu 48kHz."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    p_src, preset_id, err_msg = _resolve_voice_prompt_for_mcp(source_voice_name, allow_preset=True)
    if err_msg:
        return {"status": "error", "message": err_msg}

    src_lang, _ = detect_voice_language(source_voice_name)
    calib = calibration_text.strip() or DEFAULT_CALIBRATION_PRESETS.get(src_lang, DEFAULT_CALIBRATION_PRESETS["vi"])
    voices_dir = get_voices_dir()
    tmp_wav = None
    try:
        gen_config = VieNeuGenerationConfig(temperature=0.80, top_p=0.95, top_k=25, repetition_penalty=1.20, denoise=True)
        kwargs = {
            "voice_clone_prompt": p_src,
            "generation_config": gen_config,
            "speed": speed,
            "language": src_lang,
        }
        if preset_id:
            kwargs["preset_voice"] = preset_id
        if instruct and instruct.strip():
            kwargs["instruct"] = resolve_emotion_to_instruct(instruct)

        audio_np, sr = client.generate(calib, **kwargs)
        sr = sr or DEFAULT_SAMPLE_RATE
        if len(audio_np.shape) > 1:
            audio_np = audio_np.squeeze()

        raw_wave = to_pcm16(audio_np)
        morphed_wave = morph_audio(raw_wave, sr, pitch_steps=pitch_steps, formant_ratio=formant_ratio)
        if morphed_wave.dtype != np.int16:
            morphed_wave = np.clip(morphed_wave * 32767, -32768, 32767).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        sf.write(tmp_wav, morphed_wave, sr)

        _, new_prompt = client.create_voice(
            ref_audio_path=tmp_wav,
            ref_text=calib,
            voice_name=new_voice_name,
            smart_trim=False,
            normalize_rms=True,
            studio_mastering=False,
        )

        out_pt = os.path.join(voices_dir, f"{new_voice_name}.pt")
        out_json = os.path.join(voices_dir, f"{new_voice_name}.json")
        torch.save(new_prompt, out_pt)

        meta = {
            "voice_name": new_voice_name,
            "engine": "vieneu-v3-turbo",
            "sampling_rate": int(sr),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "studio_mastering": False,
            "mix_mode": "morph",
            "source_voice": source_voice_name,
            "pitch_steps": pitch_steps,
            "formant_ratio": formant_ratio,
            "instruct": "",
            "applied_instruct": instruct,
            "language": src_lang,
            "ref_text": calib,
        }
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, indent=2, ensure_ascii=False)

        _VOICE_LANG_CACHE.pop(new_voice_name, None)
        return {
            "status": "success",
            "message": f"Đã tạo thành công biến thể Voice Profile VieNeu '{new_voice_name}' từ '{source_voice_name}'",
            "new_voice_name": new_voice_name,
            "pitch_steps": pitch_steps,
            "formant_ratio": formant_ratio,
            "language": src_lang,
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi Mix Voice Morph: {str(e)}"}
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass


def api_mix_voice_blend(
    new_voice_name: str,
    voice_a_name: str,
    voice_b_name: str,
    blend_ratio: float = 0.5,
    calibration_text: str = "",
    pitch_steps: float = 0.0,
    formant_ratio: float = 1.0,
    speed: float = 1.0,
    colab_url: str = "",
) -> dict:
    """Lai trộn speaker embedding của 2 giọng .pt VieNeu theo tỷ lệ phần trăm."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    p_a, _, err_a = _resolve_voice_prompt_for_mcp(voice_a_name, allow_preset=False)
    if err_a:
        return {"status": "error", "message": err_a}
    p_b, _, err_b = _resolve_voice_prompt_for_mcp(voice_b_name, allow_preset=False)
    if err_b:
        return {"status": "error", "message": err_b}

    lang_a, _ = detect_voice_language(voice_a_name)
    calib = calibration_text.strip() or DEFAULT_CALIBRATION_PRESETS.get(lang_a, DEFAULT_CALIBRATION_PRESETS["vi"])
    voices_dir = get_voices_dir()
    tmp_wav = None
    try:
        blended_prompt = blend_prompts(p_a, p_b, ratio_a=blend_ratio)

        gen_config = VieNeuGenerationConfig(temperature=0.80, top_p=0.95, top_k=25, repetition_penalty=1.20, denoise=True)
        kwargs = {
            "voice_clone_prompt": blended_prompt,
            "generation_config": gen_config,
            "speed": speed,
            "language": lang_a,
        }

        audio_np, sr = client.generate(calib, **kwargs)
        sr = sr or DEFAULT_SAMPLE_RATE
        if len(audio_np.shape) > 1:
            audio_np = audio_np.squeeze()

        raw_wave = to_pcm16(audio_np)
        morphed_wave = morph_audio(raw_wave, sr, pitch_steps=pitch_steps, formant_ratio=formant_ratio)
        if morphed_wave.dtype != np.int16:
            morphed_wave = np.clip(morphed_wave * 32767, -32768, 32767).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        sf.write(tmp_wav, morphed_wave, sr)

        _, new_prompt = client.create_voice(
            ref_audio_path=tmp_wav,
            ref_text=calib,
            voice_name=new_voice_name,
            smart_trim=False,
            normalize_rms=True,
            studio_mastering=False,
        )

        out_pt = os.path.join(voices_dir, f"{new_voice_name}.pt")
        out_json = os.path.join(voices_dir, f"{new_voice_name}.json")
        torch.save(new_prompt, out_pt)

        meta = {
            "voice_name": new_voice_name,
            "engine": "vieneu-v3-turbo",
            "sampling_rate": int(sr),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "studio_mastering": False,
            "mix_mode": "blend",
            "voice_a": voice_a_name,
            "voice_b": voice_b_name,
            "blend_ratio": blend_ratio,
            "language": lang_a,
            "ref_text": calib,
        }
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, indent=2, ensure_ascii=False)

        _VOICE_LANG_CACHE.pop(new_voice_name, None)
        return {
            "status": "success",
            "message": f"Đã lai trộn thành công '{voice_a_name}' ({int(blend_ratio*100)}%) + '{voice_b_name}' ({int((1-blend_ratio)*100)}%) ➔ '{new_voice_name}'",
            "new_voice_name": new_voice_name,
            "blend_ratio": blend_ratio,
            "primary_language": lang_a,
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi Mix Voice Blend: {str(e)}"}
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass


def api_synthesize_text(
    text: str,
    voice_name: str = format_preset_display_name(DEFAULT_VIENEU_PRESET_ID),
    output_file_path: str = "",
    speed: float = 1.0,
    instruct: str = "",
    temperature: float = 0.80,
    top_p: float = 0.95,
    top_k: int = 25,
    repetition_penalty: float = 1.20,
    use_ref_codes: bool = True,
    steps: int = 32,
    guidance_scale: float = 2.0,
    language: str = "Auto",
    denoise: bool = True,
    sentence_pause: float = 0.35,
    paragraph_pause: float = 0.65,
    colab_url: str = "",
) -> dict:
    """Tổng hợp âm thanh 48kHz từ văn bản thuần bằng VieNeu-TTS v3 Turbo GPU."""
    t_input = text.strip()
    if not t_input:
        return {"status": "error", "message": "Nội dung văn bản (text) không được để trống."}

    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối. Vui lòng thiết lập colab_url qua set_colab_url."}

    prompt, preset_id, err_msg = _resolve_voice_prompt_for_mcp(voice_name, allow_preset=True)
    if err_msg:
        return {"status": "error", "message": err_msg}

    try:
        resolved_lang = language if (language and language != "Auto") else detect_text_language(t_input)

        gen_config = VieNeuGenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            use_ref_codes=use_ref_codes,
            denoise=denoise,
            num_step=steps,
            guidance_scale=guidance_scale,
        )

        kwargs = {
            "voice_clone_prompt": prompt,
            "generation_config": gen_config,
            "speed": speed,
            "language": resolved_lang,
            "sentence_pause": sentence_pause,
            "paragraph_pause": paragraph_pause,
        }
        if preset_id:
            kwargs["preset_voice"] = preset_id
        if instruct and instruct.strip():
            kwargs["instruct"] = resolve_emotion_to_instruct(instruct)

        audio_np, sr = client.generate(t_input, **kwargs)
        sr = int(sr or DEFAULT_SAMPLE_RATE)
        final_wave = to_pcm16(audio_np)

        if not output_file_path or not output_file_path.strip():
            out_dir = get_outputs_dir()
            clean_tag = re.sub(r'[^a-zA-Z0-9_\-]', '_', preset_id or voice_name)[:20] or "vieneu"
            out_path = os.path.join(out_dir, f"mcp_{clean_tag}_{int(time.time())}.wav")
        else:
            out_path = os.path.abspath(output_file_path.strip())
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

        sf.write(out_path, final_wave, sr)
        duration_s = round(len(final_wave) / sr, 2)
        sz_bytes = os.path.getsize(out_path)

        return {
            "status": "success",
            "message": f"Tổng hợp thành công audio 48kHz ({duration_s}s)",
            "output_file_path": out_path,
            "duration_seconds": duration_s,
            "sample_rate": sr,
            "file_size_bytes": sz_bytes,
            "language_used": resolved_lang,
            "voice_name": voice_name,
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi tổng hợp âm thanh: {str(e)}"}


def api_synthesize_srt(
    srt_file_path_or_content: str,
    voice_name: str = format_preset_display_name(DEFAULT_VIENEU_PRESET_ID),
    output_file_path: str = "",
    speed_factor: float = 1.0,
    temperature: float = 0.78,
    top_p: float = 0.95,
    top_k: int = 25,
    repetition_penalty: float = 1.20,
    steps: int = 32,
    language: str = "Auto",
    colab_url: str = "",
) -> dict:
    """Tổng hợp giọng đọc lồng tiếng 48kHz khớp từng giây theo file phụ đề SRT."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    prompt, preset_id, err_msg = _resolve_voice_prompt_for_mcp(voice_name, allow_preset=True)
    if err_msg:
        return {"status": "error", "message": err_msg}

    if os.path.exists(srt_file_path_or_content):
        with open(srt_file_path_or_content, "r", encoding="utf-8", errors="ignore") as f:
            srt_content = f.read()
    else:
        srt_content = (srt_file_path_or_content or "").strip()

    if not srt_content:
        return {"status": "error", "message": "Nội dung SRT không hợp lệ."}

    blocks = parse_srt_content(srt_content)
    if not blocks:
        return {"status": "error", "message": "Không tìm thấy đoạn phụ đề nào trong nội dung SRT."}

    try:
        resolved_lang = language if language != "Auto" else None
        srt_items = [
            {
                "index": b.index,
                "text": b.text,
                "start": b.start,
                "end": b.end,
            }
            for b in blocks
        ]

        gen_config = VieNeuGenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            num_step=steps,
        )
        kwargs = {
            "voice_clone_prompt": prompt,
            "generation_config": gen_config,
            "speed": speed_factor,
            "language": resolved_lang,
        }
        if preset_id:
            kwargs["preset_voice"] = preset_id

        results = client.generate_srt_batch(srt_items, **kwargs)
        merged_wave, sr = render_srt_audio_timeline(blocks, results, default_sr=DEFAULT_SAMPLE_RATE)

        if not output_file_path or not output_file_path.strip():
            out_dir = get_outputs_dir()
            out_path = os.path.join(out_dir, f"mcp_srt_{int(time.time())}.wav")
        else:
            out_path = os.path.abspath(output_file_path.strip())
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

        sf.write(out_path, merged_wave, sr)
        duration_s = round(len(merged_wave) / sr, 2)

        return {
            "status": "success",
            "message": f"Tổng hợp hoàn tất audio SRT 48kHz ({len(blocks)} câu, {duration_s}s)",
            "output_file_path": out_path,
            "sample_rate": sr,
            "total_subtitles": len(blocks),
            "duration_seconds": duration_s,
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi tổng hợp SRT: {str(e)}"}


def api_synthesize_dialogue(
    dialogue_script: str,
    speaker_1_voice: str = "[Preset] Minh Đức (Nam · Bắc · Tin tức · Đọc báo)",
    speaker_2_voice: str = "[Preset] Mai Anh (Nữ · Bắc · Tin tức · Rõ nét)",
    output_file_path: str = "",
    speaker_pause: float = 0.4,
    temperature: float = 0.80,
    top_p: float = 0.95,
    top_k: int = 25,
    repetition_penalty: float = 1.20,
    steps: int = 32,
    speed: float = 1.0,
    colab_url: str = "",
) -> dict:
    """Tổng hợp hội thoại đối đáp 2 người 48kHz (Speaker 1 và Speaker 2)."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    prompt_1, pid_1, err1 = _resolve_voice_prompt_for_mcp(speaker_1_voice, allow_preset=True)
    if err1:
        return {"status": "error", "message": f"Speaker 1: {err1}"}
    prompt_2, pid_2, err2 = _resolve_voice_prompt_for_mcp(speaker_2_voice, allow_preset=True)
    if err2:
        return {"status": "error", "message": f"Speaker 2: {err2}"}

    lines = [line.strip() for line in (dialogue_script or "").strip().splitlines() if line.strip()]
    if not lines:
        return {"status": "error", "message": "Kịch bản hội thoại trống."}

    try:
        sr = DEFAULT_SAMPLE_RATE
        segments: List[Tuple[int, str]] = []

        for line in lines:
            spk = 1
            content = line
            m = re.match(r'^([12ABab]|Speaker\s*[12]|NV[12])\s*[:\-\.](.+)$', line, re.IGNORECASE)
            if m:
                tag = m.group(1).lower()
                content = m.group(2).strip()
                if "2" in tag or "b" in tag:
                    spk = 2
            elif line.startswith(("2:", "B:")):
                spk = 2
                content = line[2:].strip()
            elif line.startswith(("1:", "A:")):
                spk = 1
                content = line[2:].strip()
            if content:
                segments.append((spk, content))

        if not segments:
            return {"status": "error", "message": "Không có câu thoại nào được tạo."}

        gen_config = VieNeuGenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            num_step=steps,
        )
        raw_waves = []
        for spk, content in segments:
            active_prompt = prompt_2 if spk == 2 else prompt_1
            active_pid = pid_2 if spk == 2 else pid_1
            kwargs = {
                "voice_clone_prompt": active_prompt,
                "generation_config": gen_config,
                "speed": speed,
            }
            if active_pid:
                kwargs["preset_voice"] = active_pid
            audio_np, cur_sr = client.generate(content, **kwargs)
            if cur_sr:
                sr = int(cur_sr)
            raw_waves.append(to_pcm16(audio_np))

        pause_samples = int(max(0.1, speaker_pause) * sr)
        pause_arr = np.zeros(pause_samples, dtype=np.int16)
        audio_parts = []
        for idx, w16 in enumerate(raw_waves):
            if idx > 0:
                audio_parts.append(pause_arr)
            audio_parts.append(w16)

        full_wave = np.concatenate(audio_parts)
        if not output_file_path or not output_file_path.strip():
            out_dir = get_outputs_dir()
            out_path = os.path.join(out_dir, f"mcp_dialogue_{int(time.time())}.wav")
        else:
            out_path = os.path.abspath(output_file_path.strip())
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

        sf.write(out_path, full_wave, sr)
        duration_s = round(len(full_wave) / sr, 2)

        return {
            "status": "success",
            "message": f"Tổng hợp thành công hội thoại 48kHz ({len(raw_waves)} lượt đối đáp, {duration_s}s)",
            "output_file_path": out_path,
            "sample_rate": sr,
            "turns": len(raw_waves),
            "duration_seconds": duration_s,
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi tổng hợp hội thoại: {str(e)}"}


def api_synthesize_studio_story(
    story_script: str,
    characters: Optional[List[Dict[str, Any]]] = None,
    output_dir: str = "",
    naming_format: str = "name_turn",
    merge_master: bool = True,
    pause_duration: float = 0.25,
    temperature: float = 0.80,
    top_p: float = 0.95,
    top_k: int = 25,
    repetition_penalty: float = 1.20,
    steps: int = 32,
    guidance_scale: float = 2.0,
    colab_url: str = "",
) -> dict:
    """
    Tổng hợp kịch bản đa nhân vật (#1, #2, #3...) ở chuẩn 48kHz, hỗ trợ cả 23+ giọng Preset VieNeu
    và giọng Clone .pt; xuất file từng lượt thoại và ghép file Master tổng.
    """
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}

    lines = [line.strip() for line in (story_script or "").strip().splitlines() if line.strip()]
    if not lines:
        return {"status": "error", "message": "Kịch bản truyện / đối thoại trống."}

    voices_dir = get_voices_dir()
    outputs_dir = get_outputs_dir()
    if not output_dir or not output_dir.strip():
        ts_dir = time.strftime("studio_%Y%m%d_%H%M%S")
        output_dir = os.path.join(outputs_dir, ts_dir)
    else:
        output_dir = os.path.abspath(output_dir.strip())
    os.makedirs(output_dir, exist_ok=True)

    roster_by_id = {}
    roster_by_name = {}

    if characters:
        for idx, char in enumerate(characters, 1):
            cid = char.get("id", idx)
            try:
                cid = int(cid)
            except Exception:
                cid = idx
            cname = (char.get("name") or f"Character {cid}").strip()
            vname = (char.get("voice_name") or "").strip()
            speed = float(char.get("speed", 1.0))
            emotion = char.get("emotion") or char.get("instruct", "")
            instruct = resolve_emotion_to_instruct(emotion)

            cinfo = {
                "id": cid,
                "name": cname,
                "voice_name": vname,
                "speed": speed,
                "instruct": instruct,
            }
            roster_by_id[cid] = cinfo
            roster_by_name[cname.lower()] = cinfo
    else:
        avail_voices = [f[:-3] for f in os.listdir(voices_dir) if f.endswith(".pt")]
        if not avail_voices:
            avail_voices = [format_preset_display_name(e) for e in get_preset_voice_entries()]
        for i in range(1, 10):
            v = avail_voices[(i - 1) % len(avail_voices)]
            cinfo = {
                "id": i,
                "name": f"Nhân vật {i}",
                "voice_name": v,
                "speed": 1.0,
                "instruct": "",
            }
            roster_by_id[i] = cinfo
            roster_by_name[f"nhân vật {i}"] = cinfo

    segments = []
    pattern_num = re.compile(
        r'^(?:\[\s*(?:speaker\s*|spk\s*)?#?(\d+)\s*\]|#(\d+)\s*[:\-]?|(?:speaker\s*|spk\s*)(\d+)\s*[:\-]|(\d+)\s*[:\-])\s*(.*)$',
        re.IGNORECASE,
    )
    pattern_named = re.compile(r'^(?:\[([^\]]+)\]|([^:\-]+))\s*[:\-]\s*(.*)$')

    current_speaker = 1
    speaker_turns: Dict[int, int] = {}
    global_seq = 1

    for line in lines:
        spk_found = None
        content = ""
        m_num = pattern_num.match(line)
        if m_num:
            spk_str = m_num.group(1) or m_num.group(2) or m_num.group(3) or m_num.group(4)
            spk_found = int(spk_str)
            content = m_num.group(5).strip()
        else:
            m_named = pattern_named.match(line)
            if m_named:
                name_tag = (m_named.group(1) or m_named.group(2) or "").strip().lower()
                if name_tag in roster_by_name:
                    spk_found = roster_by_name[name_tag]["id"]
                    content = m_named.group(3).strip()

        if spk_found is not None:
            current_speaker = spk_found
        else:
            content = line

        if not content:
            continue

        speaker_turns[current_speaker] = speaker_turns.get(current_speaker, 0) + 1
        turn_idx = speaker_turns[current_speaker]
        segments.append({
            "global_seq": global_seq,
            "speaker_id": current_speaker,
            "turn_idx": turn_idx,
            "text": content,
        })
        global_seq += 1

    if not segments:
        return {"status": "error", "message": "Không tìm thấy câu thoại hợp lệ trong kịch bản."}

    loaded_prompts: Dict[str, Tuple[Any, str]] = {}
    for seg in segments:
        sid = seg["speaker_id"]
        if sid not in roster_by_id:
            return {"status": "error", "message": f"Nhân vật #{sid} có trong kịch bản nhưng chưa được khai báo trong characters."}
        vname = roster_by_id[sid]["voice_name"]
        if not vname:
            return {"status": "error", "message": f"Nhân vật #{sid} ({roster_by_id[sid]['name']}) chưa được gán voice_name."}
        if vname not in loaded_prompts:
            prompt_obj, pid, err_m = _resolve_voice_prompt_for_mcp(vname, voices_dir=voices_dir, allow_preset=True)
            if err_m:
                return {"status": "error", "message": err_m}
            loaded_prompts[vname] = (prompt_obj, pid)

    sr = DEFAULT_SAMPLE_RATE
    raw_waves: List[Tuple[dict, np.ndarray]] = []
    individual_files: List[str] = []

    try:
        gen_config = VieNeuGenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            num_step=steps,
            guidance_scale=guidance_scale,
        )
        for seg in segments:
            sid = seg["speaker_id"]
            char_info = roster_by_id[sid]
            vname = char_info["voice_name"]
            prompt_obj, pid = loaded_prompts[vname]
            speed = char_info.get("speed", 1.0)
            instruct = char_info.get("instruct", "")

            kwargs = {
                "voice_clone_prompt": prompt_obj,
                "generation_config": gen_config,
                "speed": speed,
            }
            if pid:
                kwargs["preset_voice"] = pid
            if instruct:
                kwargs["instruct"] = instruct

            audio_np, cur_sr = client.generate(seg["text"], **kwargs)
            if cur_sr:
                sr = int(cur_sr)
            wave_int16 = to_pcm16(audio_np)

            clean_name = re.sub(r'[\/\\:*?"<>|]', '_', char_info["name"]).strip() or f"Speaker_{sid}"
            if naming_format == "seq_name_turn":
                fname = f"{seg['global_seq']:03d}_{clean_name}_{seg['turn_idx']:02d}.wav"
            else:
                fname = f"{clean_name}_{seg['turn_idx']:02d}.wav"

            seg_path = os.path.join(output_dir, fname)
            sf.write(seg_path, wave_int16, sr)
            individual_files.append(seg_path)
            raw_waves.append((seg, wave_int16))

        master_path = ""
        total_duration = 0.0
        if merge_master and raw_waves:
            pause_samples = int(max(0.05, pause_duration) * sr)
            pause_arr = np.zeros(pause_samples, dtype=np.int16)
            audio_parts = []
            for idx, (_, w16) in enumerate(raw_waves):
                if idx > 0:
                    audio_parts.append(pause_arr)
                audio_parts.append(w16)
            full_audio = np.concatenate(audio_parts)
            ts = time.strftime("%Y%m%d_%H%M%S")
            master_path = os.path.join(output_dir, f"full_story_master_{ts}.wav")
            sf.write(master_path, full_audio, sr)
            total_duration = round(len(full_audio) / float(sr), 2)

        return {
            "status": "success",
            "sample_rate": sr,
            "total_segments": len(segments),
            "characters": list(roster_by_id.values()),
            "output_dir": output_dir,
            "individual_files": individual_files,
            "master_audio_path": master_path,
            "total_duration_seconds": total_duration,
            "message": f"Đã sản xuất thành công kịch bản {len(segments)} câu thoại của {len(roster_by_id)} nhân vật (48kHz).",
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi sản xuất kịch bản Studio: {str(e)}"}


def api_get_system_status() -> dict:
    """Kiểm tra trạng thái hệ thống, VieNeu GPU Server, giọng Preset và giọng .pt."""
    cfg = load_config()
    url = cfg.get("colab_url", "").strip()
    client = ColabClient(url)

    is_online = False
    ping_info: Dict[str, Any] = {}
    if client.is_configured():
        try:
            ping_info = client.ping(timeout=10)
            is_online = True
        except Exception as e:
            ping_info = {"error": str(e)}

    voices_dir = get_voices_dir()
    pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
    preset_cnt = len(get_preset_voice_entries())

    return {
        "status": "success",
        "engine": "vieneu-v3-turbo",
        "sample_rate": DEFAULT_SAMPLE_RATE,
        "colab_connected": is_online,
        "colab_url": url,
        "gpu_details": ping_info,
        "effective_batch_size": client.get_effective_batch_size(),
        "total_preset_voices": preset_cnt,
        "total_custom_voices": len(pt_files),
        "total_voices_available": preset_cnt + len(pt_files),
        "voices_directory": voices_dir,
        "outputs_directory": get_outputs_dir(),
        "default_preset_voice": cfg.get("default_preset_voice", DEFAULT_VIENEU_PRESET_ID),
        "temperature": cfg.get("temperature", 0.80),
        "top_p": cfg.get("top_p", 0.95),
        "top_k": cfg.get("top_k", 25),
        "repetition_penalty": cfg.get("repetition_penalty", 1.20),
    }


def api_set_colab_url(colab_url: str) -> dict:
    """Cập nhật link Cloudflare trycloudflare Colab / Kaggle GPU mới."""
    url = colab_url.strip()
    if not url:
        return {"status": "error", "message": "URL không được để trống."}

    cfg = load_config()
    cfg["colab_url"] = url
    save_config(cfg)

    client = ColabClient(url)
    try:
        ping_res = client.ping(timeout=12)
        return {
            "status": "success",
            "message": "Đã cập nhật link Colab URL và kết nối máy chủ VieNeu GPU thành công!",
            "colab_url": url,
            "ping_response": ping_res,
        }
    except Exception as e:
        return {
            "status": "warning",
            "message": f"Đã lưu URL '{url}' nhưng chưa thể kết nối: {str(e)}",
            "colab_url": url,
        }


def api_purge_gpu_cache(colab_url: str = "") -> dict:
    """Dọn dẹp bộ nhớ đệm VRAM trên Colab GPU."""
    client = get_colab_client(colab_url)
    if not client.is_configured():
        return {"status": "error", "message": "Colab GPU chưa kết nối."}
    try:
        client.purge_cache(timeout=10)
        return {"status": "success", "message": "Đã giải phóng bộ nhớ đệm VRAM trên GPU."}
    except Exception as e:
        return {"status": "error", "message": f"Không thể dọn dẹp cache GPU: {str(e)}"}


def api_get_non_verbal_library() -> dict:
    """
    Trả về danh mục 3 thẻ biểu cảm gốc của VieNeu-TTS v3 Turbo ([cười], [thở dài], [hắng giọng]),
    các thẻ ngắt nhịp thời gian [pause:Xs], alias tương thích ngược và cú pháp thay thế phát âm {từ|cách đọc}.
    """
    from vieneu_studio.utils.non_verbal import NATIVE_NON_VERBAL_TAGS, PAUSE_PRESETS, TAG_ALIASES

    return {
        "success": True,
        "engine": "vieneu-v3-turbo",
        "native_tags": NATIVE_NON_VERBAL_TAGS,
        "pause_presets": [
            {"tag": tag, "description": desc, "seconds": sec} for tag, desc, sec in PAUSE_PRESETS
        ],
        "aliases": TAG_ALIASES,
        "inline_phonetic_syntax": {
            "format": "{từ_gốc|cách_đọc}",
            "description": "Chỉ định cách đọc tùy biến khi cần ép phiên âm đặc biệt (bản thân VieNeu đã đọc chuẩn sẵn hầu hết từ tiếng Anh như Derby, VAR, AC Milan).",
            "examples": [
                "Tiền vệ {Szoboszlai|Soboslai} tung cú sút xa uy lực.",
                "Thủ môn {Szczęsny|Shesny} cứu thua xuất thần.",
            ],
        },
        "guidance_for_ai_scriptwriters": (
            "VieNeu-TTS v3 Turbo hỗ trợ 3 thẻ biểu cảm gốc tiếng Việt & thẻ ngắt nhịp chính xác:\n"
            "- Dùng [cười] khi bình luận viên hoặc nhân vật bật cười tự nhiên.\n"
            "- Dùng [thở dài] khi nhân vật tiếc nuối, thở phào hoặc lắng đọng.\n"
            "- Dùng [hắng giọng] khi lấy đà trước lúc thông báo tin nóng hoặc chuyển ý.\n"
            "- Dùng [pause:0.5s] hoặc [pause:1.0s] để tạo khoảng lặng tách mục.\n"
            "(Các alias như [laugh]/[laughter] tự chuyển về [cười], [sigh] -> [thở dài].)"
        ),
    }


def api_manage_pronunciation_lexicon(
    action: str = "list",
    word: Optional[str] = None,
    reading: Optional[str] = None,
) -> dict:
    """Manages the global pronunciation lexicon (list, add, delete, clear)."""
    from vieneu_studio.utils.non_verbal import load_pronunciation_lexicon, save_pronunciation_lexicon

    lexicon = load_pronunciation_lexicon()
    action = action.lower().strip()

    if action == "list":
        return {"success": True, "count": len(lexicon), "lexicon": lexicon}
    elif action == "add":
        if not word or not reading:
            return {"success": False, "error": "Cần cung cấp cả 'word' (từ gốc) và 'reading' (cách đọc)."}
        lexicon[word.strip()] = reading.strip()
        save_pronunciation_lexicon(lexicon)
        return {
            "success": True,
            "message": f"Đã thêm '{word}' -> '{reading}' vào từ điển phát âm.",
            "total_words": len(lexicon),
        }
    elif action == "delete":
        if not word:
            return {"success": False, "error": "Cần cung cấp 'word' để xóa."}
        if word in lexicon:
            del lexicon[word]
            save_pronunciation_lexicon(lexicon)
            return {"success": True, "message": f"Đã xóa '{word}' khỏi từ điển phát âm.", "total_words": len(lexicon)}
        return {"success": False, "error": f"Không tìm thấy từ '{word}' trong từ điển."}
    elif action == "clear":
        save_pronunciation_lexicon({})
        return {"success": True, "message": "Đã xóa toàn bộ từ điển phát âm.", "total_words": 0}

    return {"success": False, "error": f"Hành động '{action}' không hợp lệ. Chọn list, add, delete, hoặc clear."}
