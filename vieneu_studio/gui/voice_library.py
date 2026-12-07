#!/usr/bin/env python3
"""
VieNeu-TTS v3 Turbo Voice Library Hub (Thư Viện Giọng Nói)
Supports both 23+ Built-in VieNeu Preset Voices and Custom Cloned .pt Voices,
Card Grid View, Table View, real-time search, instant preview playback,
metadata editing, import/export, and seamless workflow integration.
"""

import os
import sys
import re
import json
import time
import shutil
import zipfile
import logging
from typing import Optional, Dict, Any, List, Tuple

import soundfile as sf

os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia*=false")

from PySide6.QtCore import Qt, Signal, QTimer, QUrl
from PySide6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QComboBox, QSlider, QFrame, QScrollArea, QGridLayout,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QMessageBox, QFileDialog, QStackedWidget, QSizePolicy, QTextEdit, QButtonGroup
)
from PySide6.QtGui import QColor, QFont, QDesktopServices
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput

from vieneu_studio.gui.styles import get_theme_tokens
from vieneu_studio.models.config import VieNeuGenerationConfig
from vieneu_studio.utils.colab_client import DEFAULT_SAMPLE_RATE
from vieneu_studio.utils.voice_utils import (
    get_preset_voice_entries,
    format_preset_display_name,
    is_preset_voice,
    parse_preset_voice_id,
    make_preset_prompt_ref,
    is_vieneu_voice_prompt,
    is_legacy_omnivoice_prompt,
    load_voice_prompt_cached,
)


LANG_CATEGORIES = [
    ("all", "● Tất Cả", "#6366f1"),
    ("vi", "● Tiếng Việt", "#10b981"),
    ("en", "● Tiếng Anh", "#38bdf8"),
    ("ko", "● Tiếng Hàn", "#f43f5e"),
    ("ja", "● Tiếng Nhật", "#a855f7"),
    ("zh", "● Tiếng Trung", "#f59e0b"),
    ("other", "● Khác", "#94a3b8"),
]

LANG_ACCENT_COLORS = {
    "vi": "#10b981",
    "en": "#38bdf8",
    "ko": "#f43f5e",
    "ja": "#a855f7",
    "zh": "#f59e0b",
    "other": "#94a3b8",
}

LANG_DISPLAY_NAMES = {
    "vi": "Tiếng Việt",
    "en": "Tiếng Anh",
    "ko": "Tiếng Hàn",
    "ja": "Tiếng Nhật",
    "zh": "Tiếng Trung",
    "other": "Khác",
}

_VOICE_LANG_CACHE: Dict[str, Tuple[str, str]] = {}
_VOICE_SCAN_CACHE: Dict[str, Tuple[float, float, Dict[str, Any]]] = {}


def _safe_preview_filename(voice_name: str) -> str:
    raw = parse_preset_voice_id(voice_name) if is_preset_voice(voice_name) else voice_name
    safe = re.sub(r"[^\w\-]+", "_", raw, flags=re.UNICODE).strip("_")
    return f"preset_{safe or 'voice'}.wav" if is_preset_voice(voice_name) else f"{voice_name}.wav"


def detect_text_language(text: str) -> Optional[str]:
    if not text:
        return None
    if re.search(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]", text):
        return "ko"
    if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", text):
        return "ja"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]", text):
        return "vi"
    if re.search(r"[a-zA-Z]", text):
        return "en"
    return None


def detect_voice_language_robust(voice_name: str, voices_dir: str) -> Tuple[str, str]:
    if not voice_name:
        return ("vi", "Tiếng Việt")
    if is_preset_voice(voice_name):
        return ("vi", "Tiếng Việt (Preset)")
    if voice_name in _VOICE_LANG_CACHE:
        return _VOICE_LANG_CACHE[voice_name]

    detected_code = None

    json_path = os.path.join(voices_dir, f"{voice_name}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                code = meta.get("target_language") or meta.get("language")
                if code:
                    c_low = str(code).lower()
                    if any(x in c_low for x in ["nhat", "ja", "jp"]):
                        detected_code = "ja"
                    elif any(x in c_low for x in ["han", "ko", "kr"]):
                        detected_code = "ko"
                    elif any(x in c_low for x in ["trung", "zh", "cn"]):
                        detected_code = "zh"
                    elif any(x in c_low for x in ["anh", "en"]):
                        detected_code = "en"
                    elif any(x in c_low for x in ["viet", "vi"]):
                        detected_code = "vi"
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
        if any(k in nm for k in ["nhat", "japan", "jp", "japanese"]):
            detected_code = "ja"
        elif any(k in nm for k in ["han", "korea", "ko", "kr"]):
            detected_code = "ko"
        elif any(k in nm for k in ["trung", "china", "cn", "chinese"]):
            detected_code = "zh"
        elif any(k in nm for k in ["anh", "eng", "english", "global", "us", "uk"]):
            detected_code = "en"
        elif any(k in nm for k in ["viet", "vn", "vietnam", "bongda"]):
            detected_code = "vi"
        else:
            detected_code = "other"

    detected_code = detected_code or "other"
    display = LANG_DISPLAY_NAMES.get(detected_code, "Khác")
    _VOICE_LANG_CACHE[voice_name] = (detected_code, display)
    return (detected_code, display)


class VoiceLibraryManager:
    """Handles scanning, metadata management, and file operations for VieNeu Preset + Clone voices."""

    def __init__(self, base_dir: Optional[str] = None):
        if base_dir is None:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.base_dir = base_dir

    def get_voices_dir(self) -> str:
        p = os.path.join(self.base_dir, "user_data", "vieneu", "voices")
        os.makedirs(p, exist_ok=True)
        return p

    def get_previews_dir(self) -> str:
        p = os.path.join(self.base_dir, "user_data", "vieneu", "previews")
        os.makedirs(p, exist_ok=True)
        return p

    def scan_all_voices(self) -> List[Dict[str, Any]]:
        voices_dir = self.get_voices_dir()
        previews_dir = self.get_previews_dir()
        results = []

        # 1. Prepend 23+ Built-in VieNeu Preset Voices
        for entry in get_preset_voice_entries():
            disp_name = format_preset_display_name(entry)
            preview_fname = _safe_preview_filename(disp_name)
            p_cand = os.path.join(previews_dir, preview_fname)
            audio_path = p_cand if os.path.exists(p_cand) else None
            parts = [p for p in (entry.get("gender", ""), entry.get("accent", ""), entry.get("style", "")) if p]
            desc_str = " · ".join(parts) if parts else "Giọng Preset VieNeu-TTS v3 Turbo"
            results.append({
                "voice_name": disp_name,
                "preset_id": entry["id"],
                "pt_path": make_preset_prompt_ref(entry["id"]),
                "json_path": None,
                "audio_path": audio_path,
                "lang_code": "vi",
                "lang_display": "Tiếng Việt (Preset)",
                "accent_color": LANG_ACCENT_COLORS["vi"],
                "ref_text": f"Giọng Preset tích hợp sẵn của VieNeu-TTS v3 Turbo ({desc_str})",
                "ref_rms": 0.08,
                "file_size_kb": 0.0,
                "created_at": "Built-in VieNeu",
                "mix_mode": "preset",
                "instruct": desc_str,
                "emotion_name": entry.get("style", ""),
                "studio_mastering": True,
                "is_preset": True,
                "is_legacy": False,
                "is_vieneu": True,
            })

        if not os.path.exists(voices_dir):
            return results

        files = os.listdir(voices_dir)
        pt_files = sorted([f for f in files if f.endswith(".pt")])

        for f_name in pt_files:
            v_name = f_name[:-3]
            pt_path = os.path.join(voices_dir, f_name)
            json_path = os.path.join(voices_dir, f"{v_name}.json")

            try:
                pt_mtime = os.path.getmtime(pt_path)
            except OSError:
                pt_mtime = 0.0
            try:
                json_mtime = os.path.getmtime(json_path) if os.path.exists(json_path) else 0.0
            except OSError:
                json_mtime = 0.0

            if v_name in _VOICE_SCAN_CACHE:
                c_pt_mtime, c_json_mtime, cached_item = _VOICE_SCAN_CACHE[v_name]
                if c_pt_mtime == pt_mtime and c_json_mtime == json_mtime:
                    ap = cached_item.get("audio_path")
                    if ap and not os.path.exists(ap):
                        cached_item["audio_path"] = None
                    results.append(cached_item)
                    continue

            lang_code, lang_display = detect_voice_language_robust(v_name, voices_dir)
            accent_color = LANG_ACCENT_COLORS.get(lang_code, "#94a3b8")

            ref_text = ""
            ref_rms = 0.1
            mix_mode = "standard"
            created_at = ""
            emotion_name = ""
            instruct = ""
            studio_mastering = False

            if os.path.exists(json_path):
                try:
                    with open(json_path, "r", encoding="utf-8") as jf:
                        meta = json.load(jf)
                        created_at = meta.get("created_at", "")
                        mix_mode = meta.get("mix_mode", meta.get("mode", "standard"))
                        emotion_name = meta.get("emotion_name", "")
                        instruct = meta.get("instruct", "")
                        studio_mastering = meta.get("studio_mastering", False)
                        if "ref_text" in meta:
                            ref_text = meta["ref_text"]
                except Exception:
                    pass

            p = load_voice_prompt_cached(pt_path)
            is_legacy = is_legacy_omnivoice_prompt(p) if p is not None else False
            is_vn = is_vieneu_voice_prompt(p) if p is not None else False
            if p is not None:
                if not ref_text:
                    ref_text = p.get("ref_text", "") if isinstance(p, dict) else getattr(p, "ref_text", "")
                ref_rms = p.get("ref_rms", 0.1) if isinstance(p, dict) else getattr(p, "ref_rms", 0.1)

            if not created_at:
                created_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(pt_mtime or time.time()))

            file_size_kb = round(os.path.getsize(pt_path) / 1024, 1)

            audio_path = None
            for cand in (
                os.path.join(previews_dir, f"{v_name}.wav"),
                os.path.join(previews_dir, f"{v_name}.mp3"),
                os.path.join(voices_dir, f"{v_name}.wav"),
                os.path.join(voices_dir, f"{v_name}.mp3"),
            ):
                if os.path.exists(cand):
                    audio_path = cand
                    break

            item_data = {
                "voice_name": v_name,
                "pt_path": pt_path,
                "json_path": json_path if os.path.exists(json_path) else None,
                "audio_path": audio_path,
                "lang_code": lang_code,
                "lang_display": lang_display,
                "accent_color": accent_color,
                "ref_text": ref_text or "(Chưa có câu thoại mẫu)",
                "ref_rms": ref_rms,
                "file_size_kb": file_size_kb,
                "created_at": created_at,
                "mix_mode": mix_mode,
                "instruct": instruct,
                "emotion_name": emotion_name,
                "studio_mastering": studio_mastering,
                "is_preset": False,
                "is_legacy": is_legacy,
                "is_vieneu": is_vn,
            }
            _VOICE_SCAN_CACHE[v_name] = (pt_mtime, json_mtime, item_data)
            results.append(item_data)

        return results

    def delete_voice(self, voice_name: str) -> bool:
        if is_preset_voice(voice_name):
            return False
        voices_dir = self.get_voices_dir()
        previews_dir = self.get_previews_dir()
        success = False

        for ext in [".pt", ".json", ".wav", ".mp3"]:
            vp = os.path.join(voices_dir, f"{voice_name}{ext}")
            if os.path.exists(vp):
                try:
                    os.remove(vp)
                    success = True
                except Exception as e:
                    logging.warning(f"Failed to delete {vp}: {e}")

            pp = os.path.join(previews_dir, f"{voice_name}{ext}")
            if os.path.exists(pp):
                try:
                    os.remove(pp)
                except Exception:
                    pass

        _VOICE_LANG_CACHE.pop(voice_name, None)
        _VOICE_SCAN_CACHE.pop(voice_name, None)
        return success

    def rename_voice(self, old_name: str, new_name: str) -> Tuple[bool, str]:
        if is_preset_voice(old_name):
            return False, "Không thể đổi tên giọng Preset mặc định của VieNeu."
        old_name = old_name.strip()
        new_name = new_name.strip()
        if not new_name:
            return False, "Tên mới không được để trống."
        if old_name == new_name:
            return True, "Tên không đổi."

        if re.search(r'[\\/:*?"<>|]', new_name):
            return False, "Tên chứa ký tự đặc biệt không hợp lệ."

        voices_dir = self.get_voices_dir()
        previews_dir = self.get_previews_dir()

        target_pt = os.path.join(voices_dir, f"{new_name}.pt")
        if os.path.exists(target_pt):
            return False, f"Voice '{new_name}' đã tồn tại trong thư viện."

        for ext in [".pt", ".json", ".wav", ".mp3"]:
            old_p = os.path.join(voices_dir, f"{old_name}{ext}")
            new_p = os.path.join(voices_dir, f"{new_name}{ext}")
            if os.path.exists(old_p):
                try:
                    os.rename(old_p, new_p)
                except Exception as e:
                    return False, f"Lỗi đổi tên {old_p}: {e}"

        for ext in [".wav", ".mp3"]:
            old_pp = os.path.join(previews_dir, f"{old_name}{ext}")
            new_pp = os.path.join(previews_dir, f"{new_name}{ext}")
            if os.path.exists(old_pp):
                try:
                    os.rename(old_pp, new_pp)
                except Exception:
                    pass

        json_p = os.path.join(voices_dir, f"{new_name}.json")
        if os.path.exists(json_p):
            try:
                with open(json_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta["voice_name"] = new_name
                with open(json_p, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)
            except Exception:
                pass

        _VOICE_LANG_CACHE.pop(old_name, None)
        _VOICE_SCAN_CACHE.pop(old_name, None)
        return True, "Đổi tên thành công."

    def save_voice_metadata(self, voice_name: str, meta_data: dict) -> bool:
        voices_dir = self.get_voices_dir()
        json_p = os.path.join(voices_dir, f"{voice_name}.json")
        try:
            cur = {}
            if os.path.exists(json_p):
                with open(json_p, "r", encoding="utf-8") as f:
                    cur = json.load(f)
            cur.update(meta_data)
            cur["voice_name"] = voice_name
            with open(json_p, "w", encoding="utf-8") as f:
                json.dump(cur, f, indent=2, ensure_ascii=False)
            _VOICE_LANG_CACHE.pop(voice_name, None)
            _VOICE_SCAN_CACHE.pop(voice_name, None)
            return True
        except Exception as e:
            logging.error(f"Failed to save metadata for {voice_name}: {e}")
            return False

    def export_voices_zip(self, voice_names: List[str], target_zip_path: str) -> Tuple[bool, str]:
        custom_names = [v for v in voice_names if not is_preset_voice(v)]
        if not custom_names:
            return False, "Hiện chưa có giọng Clone (.pt) tùy chỉnh nào để xuất (giọng Preset luôn tích hợp sẵn)."
        voices_dir = self.get_voices_dir()
        previews_dir = self.get_previews_dir()

        try:
            with zipfile.ZipFile(target_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for v in custom_names:
                    pt = os.path.join(voices_dir, f"{v}.pt")
                    if os.path.exists(pt):
                        zf.write(pt, arcname=f"{v}.pt")
                    js = os.path.join(voices_dir, f"{v}.json")
                    if os.path.exists(js):
                        zf.write(js, arcname=f"{v}.json")
                    for p in [os.path.join(previews_dir, f"{v}.wav"), os.path.join(voices_dir, f"{v}.wav")]:
                        if os.path.exists(p):
                            zf.write(p, arcname=f"{v}.wav")
                            break
            return True, f"Đã xuất thành công {len(custom_names)} giọng vào file zip."
        except Exception as e:
            return False, f"Lỗi khi xuất file zip: {e}"

    def import_voice_file(self, src_file: str) -> Tuple[bool, str]:
        if not os.path.exists(src_file):
            return False, "File nguồn không tồn tại."

        voices_dir = self.get_voices_dir()

        if src_file.endswith(".zip"):
            try:
                count = 0
                with zipfile.ZipFile(src_file, "r") as zf:
                    for name in zf.namelist():
                        if name.endswith(".pt") or name.endswith(".json") or name.endswith(".wav"):
                            base_name = os.path.basename(name)
                            if base_name:
                                zf.extract(name, voices_dir)
                                if name != base_name:
                                    extracted = os.path.join(voices_dir, name)
                                    target = os.path.join(voices_dir, base_name)
                                    shutil.move(extracted, target)
                                if base_name.endswith(".pt"):
                                    count += 1
                _VOICE_SCAN_CACHE.clear()
                return True, f"Đã nhập thành công {count} profile giọng từ file zip."
            except Exception as e:
                return False, f"Lỗi giải nén zip: {e}"

        elif src_file.endswith(".pt"):
            base_name = os.path.basename(src_file)
            target_pt = os.path.join(voices_dir, base_name)
            try:
                shutil.copy2(src_file, target_pt)
                v_name = base_name[:-3]
                src_json = os.path.splitext(src_file)[0] + ".json"
                if os.path.exists(src_json):
                    shutil.copy2(src_json, os.path.join(voices_dir, f"{v_name}.json"))
                else:
                    code, _ = detect_voice_language_robust(v_name, voices_dir)
                    self.save_voice_metadata(v_name, {
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "target_language": code,
                        "mode": "standard"
                    })
                _VOICE_SCAN_CACHE.pop(v_name, None)
                return True, f"Đã nhập thành công voice '{v_name}' vào thư viện."
            except Exception as e:
                return False, f"Lỗi sao chép file .pt: {e}"
        else:
            return False, "Chỉ hỗ trợ file .pt hoặc file gói .zip."


class VoiceCardWidget(QFrame):
    play_requested = Signal(str, str)
    stop_requested = Signal()
    voice_selected = Signal(str)
    edit_requested = Signal(str)
    delete_requested = Signal(str)
    create_sample_requested = Signal(str)

    def __init__(self, data: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.data = data
        self.voice_name = data["voice_name"]
        self.audio_path = data["audio_path"]
        self.accent_color = data.get("accent_color", "#38bdf8")
        self.is_playing = False
        self.is_preset = bool(data.get("is_preset", False))
        self.is_legacy = bool(data.get("is_legacy", False))
        self.init_ui()

    def init_ui(self):
        self.setObjectName("voiceCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setMinimumWidth(280)
        self.setMaximumWidth(380)
        self.setFixedHeight(235)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        t = get_theme_tokens()
        lang_color = self.accent_color

        lbl_lang = QLabel(f"● {self.data['lang_display']}")
        lbl_lang.setStyleSheet(f"""
            QLabel {{
                background-color: {t['surface_code']};
                color: {lang_color};
                border: 1px solid {lang_color}66;
                border-radius: 5px;
                padding: 3px 8px;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.3px;
            }}
        """)
        top_row.addWidget(lbl_lang)

        mode_str = self.data.get("mix_mode", "standard")
        if self.is_preset:
            mode_label = "⭐ Preset"
            badge_bg, badge_fg, badge_bd = t["success_bg"], t["success_text"], t["success_border"]
        elif self.is_legacy:
            mode_label = "⚠️ Legacy 25Hz"
            badge_bg, badge_fg, badge_bd = t["warn_bg"], t["warn_text"], t["warn_border"]
        else:
            mode_label = "🎙️ VieNeu 48k"
            if "cross" in mode_str:
                mode_label = "🌐 Đa Ngữ"
            elif "morph" in mode_str:
                mode_label = "🎛️ Morph"
            elif "blend" in mode_str:
                mode_label = "🧬 Blend"
            badge_bg, badge_fg, badge_bd = t["indigo_bg"], t["indigo_text"], t["indigo_border"]

        lbl_mode = QLabel(mode_label)
        lbl_mode.setStyleSheet(f"""
            QLabel {{
                background-color: {badge_bg};
                color: {badge_fg};
                border: 1px solid {badge_bd};
                border-radius: 5px;
                padding: 3px 7px;
                font-size: 10px;
                font-weight: 600;
            }}
        """)
        top_row.addWidget(lbl_mode)
        top_row.addStretch()

        size_txt = "Built-in" if self.is_preset else f"{self.data['file_size_kb']} KB"
        lbl_size = QLabel(size_txt)
        lbl_size.setStyleSheet(f"color: {t['text_muted']}; font-size: 11px; font-family: Consolas, monospace;")
        top_row.addWidget(lbl_size)
        layout.addLayout(top_row)

        lbl_name = QLabel(self.voice_name)
        lbl_name.setStyleSheet(f"""
            QLabel {{
                color: {t['accent_text']};
                font-size: 13.5px;
                font-weight: 800;
                letter-spacing: 0.2px;
            }}
        """)
        lbl_name.setWordWrap(False)
        lbl_name.setToolTip(f"<b>Profile:</b> {self.voice_name}")
        layout.addWidget(lbl_name)

        ref_txt = self.data.get("ref_text", "").strip()
        if self.is_legacy:
            ref_txt = f"[Định dạng OmniVoice cũ 25Hz - cần tạo lại từ .wav cho VieNeu] {ref_txt}"
        display_txt = ref_txt[:82] + "..." if len(ref_txt) > 85 else ref_txt

        lbl_ref = QLabel(f'“ {display_txt} ”')
        lbl_ref.setToolTip(f"<b>Mô tả / Câu nói mẫu:</b><br>{ref_txt}")
        lbl_ref.setWordWrap(True)
        lbl_ref.setFixedHeight(50)
        lbl_ref.setStyleSheet(f"""
            QLabel {{
                color: {t['text_secondary']};
                font-size: 11px;
                font-style: italic;
                background-color: {t['surface_subtle']};
                border: 1px solid {t['border']};
                border-radius: 6px;
                padding: 5px 8px;
            }}
        """)
        layout.addWidget(lbl_ref)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)
        date_str = self.data.get("created_at", "").split(" ")[0]
        lbl_date = QLabel(f"📅 {date_str}")
        lbl_date.setStyleSheet(f"color: {t['text_muted']}; font-size: 10px;")
        meta_row.addWidget(lbl_date)

        if self.data.get("studio_mastering"):
            lbl_mst = QLabel("✨ Studio 48kHz")
            lbl_mst.setStyleSheet(f"color: {t['success_text']}; font-size: 10px; font-weight: bold;")
            meta_row.addWidget(lbl_mst)

        meta_row.addStretch()
        layout.addLayout(meta_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self.btn_play = QPushButton("▶ Nghe Thử")
        self.btn_play.setFixedHeight(30)
        self.btn_play.setCursor(Qt.PointingHandCursor)
        self.btn_play.clicked.connect(self.on_toggle_play)
        btn_row.addWidget(self.btn_play, stretch=3)

        self.btn_select = QPushButton("⚡ Chọn")
        self.btn_select.setFixedHeight(30)
        self.btn_select.setToolTip("Gán giọng này cho luồng làm việc đang mở")
        self.btn_select.setCursor(Qt.PointingHandCursor)
        self.btn_select.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7c3aed, stop:1 #2563eb);
                color: #ffffff;
                font-weight: 700;
                font-size: 11px;
                border: none;
                border-radius: 6px;
                padding: 0px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8b5cf6, stop:1 #3b82f6);
            }
        """)
        self.btn_select.clicked.connect(lambda: self.voice_selected.emit(self.voice_name))
        btn_row.addWidget(self.btn_select, stretch=3)

        self.btn_edit = QPushButton("✎ Sửa")
        self.btn_edit.setFixedSize(52, 30)
        self.btn_edit.setCursor(Qt.PointingHandCursor)
        self.btn_edit.setEnabled(not self.is_preset)
        self.btn_edit.setToolTip("Giọng Preset mặc định" if self.is_preset else "Chỉnh sửa thông tin / Đổi tên giọng")
        self.btn_edit.setStyleSheet(f"""
            QPushButton {{
                background-color: {t['surface_alt']};
                border: 1px solid {t['border']};
                color: {t['accent_text']};
                border-radius: 6px;
                font-weight: 600;
                font-size: 11px;
                padding: 0px;
            }}
            QPushButton:hover:enabled {{
                background-color: {t['surface_hover']};
                border-color: {t['accent_bright']};
                color: {t['text_primary']};
            }}
        """)
        self.btn_edit.clicked.connect(lambda: self.edit_requested.emit(self.voice_name))
        btn_row.addWidget(self.btn_edit)

        self.btn_del = QPushButton("✕ Xóa")
        self.btn_del.setFixedSize(52, 30)
        self.btn_del.setCursor(Qt.PointingHandCursor)
        self.btn_del.setEnabled(not self.is_preset)
        self.btn_del.setToolTip("Giọng Preset mặc định" if self.is_preset else "Xóa profile giọng này")
        self.btn_del.setStyleSheet(f"""
            QPushButton {{
                background-color: {t['error_bg']};
                border: 1px solid {t['error_border']};
                color: {t['error_text']};
                border-radius: 6px;
                font-weight: 600;
                font-size: 11px;
                padding: 0px;
            }}
            QPushButton:hover:enabled {{
                background-color: #dc2626;
                border-color: #ef4444;
                color: #ffffff;
            }}
        """)
        self.btn_del.clicked.connect(lambda: self.delete_requested.emit(self.voice_name))
        btn_row.addWidget(self.btn_del)

        layout.addLayout(btn_row)
        self.update_style()

    def update_style(self):
        t = get_theme_tokens()
        if self.is_playing:
            self.setStyleSheet(f"""
                QFrame#voiceCard {{
                    background-color: {t['accent_bg']};
                    border: 2px solid {t['accent_bright']};
                    border-radius: 10px;
                }}
            """)
            self.btn_play.setText("⏹ Dừng ▂▃▅")
            self.btn_play.setStyleSheet(f"""
                QPushButton {{
                    background-color: {t['success_bg']};
                    color: {t['success_text']};
                    font-weight: bold;
                    font-size: 11px;
                    border: 1px solid {t['success_border']};
                    border-radius: 6px;
                    padding: 0px;
                }}
                QPushButton:hover {{
                    background-color: #059669;
                    color: #ffffff;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QFrame#voiceCard {{
                    background-color: {t['surface']};
                    border: 1px solid {t['border']};
                    border-radius: 10px;
                }}
                QFrame#voiceCard:hover {{
                    border: 1px solid {self.accent_color};
                    background-color: {t['surface_hover']};
                }}
            """)
            self.btn_play.setText("▶ Nghe Thử")
            self.btn_play.setStyleSheet(f"""
                QPushButton {{
                    background-color: {t['accent_bg']};
                    color: {t['accent_text']};
                    font-weight: 700;
                    font-size: 11px;
                    border: 1px solid {t['accent_border']};
                    border-radius: 6px;
                    padding: 0px;
                }}
                QPushButton:hover {{
                    background-color: #2563eb;
                    color: #ffffff;
                }}
            """)

    def set_playing(self, playing: bool):
        self.is_playing = playing
        self.update_style()

    def on_toggle_play(self):
        if self.is_playing:
            self.stop_requested.emit()
        else:
            if self.audio_path and os.path.exists(self.audio_path):
                self.play_requested.emit(self.voice_name, self.audio_path)
            else:
                self.create_sample_requested.emit(self.voice_name)

    def mouseDoubleClickEvent(self, event):
        self.voice_selected.emit(self.voice_name)
        event.accept()


class VoiceBottomPlayerBar(QFrame):
    create_sample_needed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_voice_name = ""
        self.current_audio_path = ""
        self.is_playing = False
        self.eq_phase = 0

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.audio_output.setVolume(1.0)

        self.player.positionChanged.connect(self.on_position_changed)
        self.player.durationChanged.connect(self.on_duration_changed)
        self.player.playbackStateChanged.connect(self.on_playback_state_changed)

        self.eq_timer = QTimer(self)
        self.eq_timer.setInterval(120)
        self.eq_timer.timeout.connect(self.animate_eq)

        self.init_ui()

    def init_ui(self):
        t = get_theme_tokens()
        self.setObjectName("bottomPlayerBar")
        self.setStyleSheet(f"""
            QFrame#bottomPlayerBar {{
                background-color: {t['surface']};
                border-top: 1px solid {t['border']};
                padding: 6px 14px;
            }}
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(12)

        self.btn_play_toggle = QPushButton("▶")
        self.btn_play_toggle.setFixedSize(40, 40)
        self.btn_play_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_play_toggle.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6366f1, stop:1 #2563eb);
                color: #ffffff;
                font-size: 16px;
                font-weight: 800;
                border-radius: 20px;
                border: none;
                padding: 0px;
                text-align: center;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4f46e5, stop:1 #1d4ed8);
            }
        """)
        self.btn_play_toggle.clicked.connect(self.toggle_play)
        layout.addWidget(self.btn_play_toggle)

        info_layout = QVBoxLayout()
        info_layout.setSpacing(2)

        self.lbl_track_title = QLabel("🎵 Sẵn sàng nghe thử · Chọn giọng bất kỳ để phát")
        self.lbl_track_title.setStyleSheet(f"color: {t['accent_text']}; font-weight: 700; font-size: 12px;")
        info_layout.addWidget(self.lbl_track_title)

        self.lbl_time = QLabel("00:00 / 00:00 · 48kHz VieNeu PCM")
        self.lbl_time.setStyleSheet(f"color: {t['text_muted']}; font-size: 11px; font-family: Consolas, monospace;")
        info_layout.addWidget(self.lbl_time)
        layout.addLayout(info_layout)

        self.slider_seek = QSlider(Qt.Horizontal)
        self.slider_seek.setRange(0, 1000)
        self.slider_seek.setValue(0)
        self.slider_seek.setCursor(Qt.PointingHandCursor)
        self.slider_seek.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                height: 7px;
                background: {t['surface_alt']};
                border-radius: 3px;
            }}
            QSlider::sub-page:horizontal {{
                background: #2563eb;
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: #ffffff;
                border: 2px solid #2563eb;
                width: 14px;
                margin-top: -4px;
                margin-bottom: -4px;
                border-radius: 7px;
            }}
        """)
        self.slider_seek.sliderMoved.connect(self.on_seek_moved)
        layout.addWidget(self.slider_seek, stretch=1)

        self.btn_stop = QPushButton("⏹ Dừng")
        self.btn_stop.setFixedSize(72, 30)
        self.btn_stop.setToolTip("Dừng phát âm thanh")
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.setStyleSheet(f"""
            QPushButton {{
                background-color: {t['surface_alt']};
                border: 1px solid {t['border']};
                color: {t['text_primary']};
                border-radius: 6px;
                font-size: 11px;
                font-weight: 600;
                padding: 0px;
            }}
            QPushButton:hover {{
                background-color: {t['surface_hover']};
            }}
        """)
        self.btn_stop.clicked.connect(self.stop_playback)
        layout.addWidget(self.btn_stop)

        self.btn_mute = QPushButton("🔊")
        self.btn_mute.setFixedSize(30, 30)
        self.btn_mute.setToolTip("Tắt / Bật tiếng nhanh")
        self.btn_mute.setCursor(Qt.PointingHandCursor)
        self.btn_mute.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                font-size: 14px;
                padding: 0px;
            }
        """)
        self.btn_mute.clicked.connect(self.toggle_mute)
        layout.addWidget(self.btn_mute)

        self.slider_vol = QSlider(Qt.Horizontal)
        self.slider_vol.setRange(0, 100)
        self.slider_vol.setValue(100)
        self.slider_vol.setFixedWidth(75)
        self.slider_vol.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                height: 5px;
                background: {t['surface_alt']};
                border-radius: 2px;
            }}
            QSlider::sub-page:horizontal {{
                background: #2563eb;
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: #ffffff;
                border: 1px solid #2563eb;
                width: 10px;
                margin-top: -3px;
                margin-bottom: -3px;
                border-radius: 5px;
            }}
        """)
        self.slider_vol.valueChanged.connect(lambda v: self.audio_output.setVolume(v / 100.0))
        layout.addWidget(self.slider_vol)

        self.btn_gen_sample = QPushButton("⚡ Tạo Mẫu Nghe (3s)")
        self.btn_gen_sample.setFixedHeight(30)
        self.btn_gen_sample.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_gen_sample.setToolTip("Bấm để tạo nhanh mẫu nghe thử 3 giây 48kHz qua Colab/Kaggle GPU.")
        self.btn_gen_sample.setStyleSheet(f"""
            QPushButton {{
                background-color: {t['success_bg']};
                color: {t['success_text']};
                border: 1px solid {t['success_border']};
                border-radius: 6px;
                padding: 0 10px;
                font-weight: 700;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background-color: #059669;
                color: #ffffff;
            }}
        """)
        self.btn_gen_sample.clicked.connect(self.on_click_gen_sample)
        self.btn_gen_sample.hide()
        layout.addWidget(self.btn_gen_sample)

    def play_voice(self, voice_name: str, audio_path: Optional[str] = None):
        self.current_voice_name = voice_name
        self.current_audio_path = audio_path or ""

        if not audio_path or not os.path.exists(audio_path):
            self.lbl_track_title.setText(f"⚠️ {voice_name}: Chưa có file nghe thử (.wav)")
            self.lbl_time.setText("Cần kết nối Colab/Kaggle GPU để tạo mẫu 3 giây")
            self.btn_play_toggle.setText("▶")
            self.btn_gen_sample.show()
            self.eq_timer.stop()
            return

        self.btn_gen_sample.hide()
        self.player.setSource(QUrl.fromLocalFile(audio_path))
        self.player.play()
        self.btn_play_toggle.setText("⏸")
        self.is_playing = True
        self.eq_timer.start()

    def stop_playback(self):
        self.player.stop()
        self.btn_play_toggle.setText("▶")
        self.is_playing = False
        self.slider_seek.setValue(0)
        self.lbl_track_title.setText(f"⏹ Đã dừng: {self.current_voice_name}" if self.current_voice_name else "🎵 Sẵn sàng nghe thử")
        self.lbl_time.setText("00:00 / 00:00 · 48kHz VieNeu PCM")
        self.eq_timer.stop()

    def toggle_play(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.btn_play_toggle.setText("▶")
            self.eq_timer.stop()
        elif self.player.playbackState() == QMediaPlayer.PlaybackState.PausedState:
            self.player.play()
            self.btn_play_toggle.setText("⏸")
            self.eq_timer.start()
        elif self.current_audio_path and os.path.exists(self.current_audio_path):
            self.player.play()
            self.btn_play_toggle.setText("⏸")
            self.eq_timer.start()

    def toggle_mute(self):
        if self.audio_output.isMuted():
            self.audio_output.setMuted(False)
            self.btn_mute.setText("🔊")
        else:
            self.audio_output.setMuted(True)
            self.btn_mute.setText("🔇")

    def animate_eq(self):
        eq_patterns = [" ▂▃▅▆", "▂▃▅▆▇", "▃▅▆▇▆", "▅▆▇▅▃", "▆▇▅▃▂", "▇▅▃▂ "]
        self.eq_phase = (self.eq_phase + 1) % len(eq_patterns)
        self.lbl_track_title.setText(f"{eq_patterns[self.eq_phase]} Đang phát: {self.current_voice_name}")

    def on_position_changed(self, pos_ms: int):
        dur_ms = self.player.duration()
        if dur_ms > 0:
            self.slider_seek.setValue(int(pos_ms * 1000 / dur_ms))
            cur_s = pos_ms // 1000
            tot_s = dur_ms // 1000
            self.lbl_time.setText(f"{cur_s // 60:02d}:{cur_s % 60:02d} / {tot_s // 60:02d}:{tot_s % 60:02d} · 48kHz PCM")

    def on_duration_changed(self, dur_ms: int):
        if dur_ms > 0:
            tot_s = dur_ms // 1000
            self.lbl_time.setText(f"00:00 / {tot_s // 60:02d}:{tot_s % 60:02d} · 48kHz PCM")

    def on_playback_state_changed(self, state):
        if state == QMediaPlayer.PlaybackState.StoppedState:
            self.btn_play_toggle.setText("▶")
            self.is_playing = False
            self.eq_timer.stop()
            self.lbl_track_title.setText(f"⏹ Đã dừng: {self.current_voice_name}" if self.current_voice_name else "🎵 Sẵn sàng nghe thử")

    def on_seek_moved(self, val: int):
        dur_ms = self.player.duration()
        if dur_ms > 0:
            self.player.setPosition(int(val * dur_ms / 1000))

    def on_click_gen_sample(self):
        if self.current_voice_name:
            self.create_sample_needed.emit(self.current_voice_name)


class VoiceEditDialog(QDialog):
    def __init__(self, data: Dict[str, Any], manager: VoiceLibraryManager, parent=None):
        super().__init__(parent)
        self.data = data
        self.manager = manager
        self.setWindowTitle(f"✎ Chỉnh Sửa Profile · {data['voice_name']}")
        self.resize(520, 420)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        lbl_head = QLabel("✎ THIẾT LẬP THÔNG TIN PROFILE GIỌNG MẪU")
        lbl_head.setStyleSheet("color: #38bdf8; font-weight: 800; font-size: 13px; letter-spacing: 0.3px;")
        layout.addWidget(lbl_head)

        layout.addWidget(QLabel("Tên Profile Giọng (Voice Name):"))
        self.txt_name = QLineEdit(self.data["voice_name"])
        layout.addWidget(self.txt_name)

        layout.addWidget(QLabel("Nhóm Ngôn Ngữ (Language Group):"))
        self.cb_lang = QComboBox()
        for code, label, _ in LANG_CATEGORIES[1:]:
            self.cb_lang.addItem(label, code)
        cur_idx = self.cb_lang.findData(self.data["lang_code"])
        if cur_idx >= 0:
            self.cb_lang.setCurrentIndex(cur_idx)
        layout.addWidget(self.cb_lang)

        layout.addWidget(QLabel("Câu Nói Mẫu (Reference Text):"))
        self.txt_ref = QTextEdit()
        self.txt_ref.setPlainText(self.data.get("ref_text", ""))
        self.txt_ref.setMaximumHeight(90)
        layout.addWidget(self.txt_ref)

        layout.addWidget(QLabel("Phong Cách / Ghi Chú:"))
        self.txt_instruct = QLineEdit(self.data.get("instruct", ""))
        self.txt_instruct.setPlaceholderText("VD: bình luận viên bóng đá, kể chuyện trầm ấm...")
        layout.addWidget(self.txt_instruct)

        btn_box = QHBoxLayout()
        btn_box.addStretch()

        btn_cancel = QPushButton("Hủy")
        btn_cancel.setProperty("class", "btnSecondary")
        btn_cancel.clicked.connect(self.reject)
        btn_box.addWidget(btn_cancel)

        btn_save = QPushButton("💾 Lưu Thay Đổi")
        btn_save.setProperty("class", "btnPrimaryAction")
        btn_save.clicked.connect(self.save_changes)
        btn_box.addWidget(btn_save)

        layout.addLayout(btn_box)

    def save_changes(self):
        old_name = self.data["voice_name"]
        new_name = self.txt_name.text().strip()
        new_lang_code = self.cb_lang.currentData()
        new_ref = self.txt_ref.toPlainText().strip()
        new_instruct = self.txt_instruct.text().strip()

        if new_name != old_name:
            ok, msg = self.manager.rename_voice(old_name, new_name)
            if not ok:
                QMessageBox.warning(self, "Lỗi Đổi Tên", msg)
                return
            target_name = new_name
        else:
            target_name = old_name

        self.manager.save_voice_metadata(target_name, {
            "target_language": new_lang_code,
            "language": new_lang_code,
            "ref_text": new_ref,
            "instruct": new_instruct
        })
        self.accept()


class VoiceLibraryDialog(QDialog):
    voice_applied = Signal(str)

    def __init__(self, colab_client=None, parent=None, picker_mode: bool = False):
        super().__init__(parent)
        self.colab_client = colab_client
        self.picker_mode = picker_mode
        self.selected_voice_name = ""

        self.manager = VoiceLibraryManager()
        self.all_voices: List[Dict[str, Any]] = []
        self.filtered_voices: List[Dict[str, Any]] = []
        self.current_lang_filter = "all"
        self.current_view_mode = "grid"

        self.active_playing_card: Optional[VoiceCardWidget] = None
        self.active_playing_voice_name: str = ""

        self.setWindowTitle("🎧 Thư Viện Giọng Nói · VieNeu-TTS v3 Turbo Studio")
        self.resize(1160, 740)
        self.init_ui()
        self.reload_voices()

    def init_ui(self):
        self.setStyleSheet("""
            QWidget {
                font-family: 'Segoe UI', 'Malgun Gothic', 'Meiryo', 'Microsoft YaHei', 'Segoe UI Emoji', sans-serif;
            }
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 12, 14, 10)
        main_layout.setSpacing(10)

        row1 = QHBoxLayout()
        row1.setSpacing(10)

        t = get_theme_tokens()
        lbl_title = QLabel(f"🎧 THƯ VIỆN GIỌNG NÓI · <span style='color: {t['purple_text']};'>VIENEU VOICE HUB</span>")
        lbl_title.setStyleSheet(f"font-size: 15px; font-weight: 800; color: {t['accent_text']}; letter-spacing: 0.5px;")
        lbl_title.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        row1.addWidget(lbl_title)

        self.lbl_total_badge = QLabel("(0 Profiles)")
        self.lbl_total_badge.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.lbl_total_badge.setStyleSheet(f"color: {t['indigo_text']}; background: {t['indigo_bg']}; border: 1px solid {t['indigo_border']}; border-radius: 4px; padding: 2px 8px; font-size: 11px; font-weight: bold;")
        row1.addWidget(self.lbl_total_badge)

        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("🔍 Tìm theo tên giọng Preset / Clone, giọng vùng miền, phong cách...")
        self.txt_search.setClearButtonEnabled(True)
        self.txt_search.textChanged.connect(self.apply_filter)
        self.txt_search.setMinimumWidth(240)
        row1.addWidget(self.txt_search, stretch=1)

        self.btn_import = QPushButton("📥 Nhập Voice")
        self.btn_import.setProperty("class", "btnSecondary")
        self.btn_import.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_import.setToolTip("Nhập file .pt hoặc file gói .zip vào thư viện")
        self.btn_import.setStyleSheet("padding: 5px 12px; font-weight: 600;")
        self.btn_import.clicked.connect(self.import_voice)
        row1.addWidget(self.btn_import)

        self.btn_export = QPushButton("📤 Xuất Sao Lưu")
        self.btn_export.setProperty("class", "btnSecondary")
        self.btn_export.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_export.setToolTip("Đóng gói toàn bộ giọng Clone (.pt) thành file .zip")
        self.btn_export.setStyleSheet("padding: 5px 12px; font-weight: 600;")
        self.btn_export.clicked.connect(self.export_voices)
        row1.addWidget(self.btn_export)

        self.btn_open_folder = QPushButton("📂 Mở Thư Mục")
        self.btn_open_folder.setProperty("class", "btnSecondary")
        self.btn_open_folder.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_open_folder.setToolTip("Mở thư mục user_data/vieneu/voices trong Windows Explorer")
        self.btn_open_folder.setStyleSheet("padding: 5px 12px; font-weight: 600;")
        self.btn_open_folder.clicked.connect(self.open_voices_folder)
        row1.addWidget(self.btn_open_folder)

        main_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)

        self.filter_buttons: Dict[str, QPushButton] = {}
        for code, label, accent_color in LANG_CATEGORIES:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked, c=code: self.on_lang_filter_clicked(c))
            self.filter_buttons[code] = btn
            row2.addWidget(btn)

        self.filter_buttons["all"].setChecked(True)
        row2.addStretch()

        lbl_sort = QLabel("Sắp xếp:")
        lbl_sort.setStyleSheet("color: #94a3b8; font-size: 11px;")
        row2.addWidget(lbl_sort)

        self.cb_sort = QComboBox()
        self.cb_sort.addItem("⭐ Preset trước · Mới nhất", "default")
        self.cb_sort.addItem("📅 Mới nhất", "newest")
        self.cb_sort.addItem("📅 Cũ nhất", "oldest")
        self.cb_sort.addItem("🔤 Tên A - Z", "name_asc")
        self.cb_sort.addItem("🔤 Tên Z - A", "name_desc")
        self.cb_sort.addItem("📦 Dung lượng", "size")
        self.cb_sort.currentIndexChanged.connect(self.apply_filter)
        row2.addWidget(self.cb_sort)

        self.btn_mode_grid = QPushButton("🎴 Thẻ Card")
        self.btn_mode_grid.setCheckable(True)
        self.btn_mode_grid.setChecked(True)
        self.btn_mode_grid.setMinimumWidth(88)
        self.btn_mode_grid.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_mode_grid.setStyleSheet("padding: 4px 10px; font-weight: 600; font-size: 11px;")
        self.btn_mode_grid.clicked.connect(lambda: self.switch_view_mode("grid"))
        row2.addWidget(self.btn_mode_grid)

        self.btn_mode_table = QPushButton("📋 Danh Sách")
        self.btn_mode_table.setCheckable(True)
        self.btn_mode_table.setMinimumWidth(88)
        self.btn_mode_table.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_mode_table.setStyleSheet("padding: 4px 10px; font-weight: 600; font-size: 11px;")
        self.btn_mode_table.clicked.connect(lambda: self.switch_view_mode("table"))
        row2.addWidget(self.btn_mode_table)

        self.view_btn_group = QButtonGroup(self)
        self.view_btn_group.addButton(self.btn_mode_grid)
        self.view_btn_group.addButton(self.btn_mode_table)

        self.btn_refresh = QPushButton("🔄 Tải Lại")
        self.btn_refresh.setMinimumWidth(78)
        self.btn_refresh.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_refresh.setProperty("class", "btnSecondary")
        self.btn_refresh.setStyleSheet("padding: 4px 10px; font-weight: 600; font-size: 11px;")
        self.btn_refresh.clicked.connect(self.reload_voices)
        row2.addWidget(self.btn_refresh)

        main_layout.addLayout(row2)

        self.content_stack = QStackedWidget()

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setStyleSheet(f"QScrollArea {{ border: 1px solid {t['border']}; border-radius: 8px; background-color: {t['bg_window']}; }}")

        self.grid_container = QWidget()
        self.grid_layout = QGridLayout(self.grid_container)
        self.grid_layout.setContentsMargins(12, 12, 12, 12)
        self.grid_layout.setSpacing(12)
        self.grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll_area.setWidget(self.grid_container)
        self.content_stack.addWidget(self.scroll_area)

        self.table_view = QTableWidget()
        self.table_view.setColumnCount(7)
        self.table_view.setHorizontalHeaderLabels([
            "Nghe", "Tên Voice Profile", "Ngôn Ngữ", "Loại", "Mô Tả / Câu Mẫu", "Dung Lượng", "Thao Tác"
        ])
        self.table_view.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.table_view.setColumnWidth(0, 85)
        self.table_view.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_view.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table_view.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table_view.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table_view.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.table_view.horizontalHeader().setSectionResizeMode(6, QHeaderView.Fixed)
        self.table_view.setColumnWidth(6, 185)

        self.table_view.verticalHeader().setDefaultSectionSize(48)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_view.setStyleSheet(f"""
            QTableWidget {{
                background-color: {t['table_bg']};
                border: 1px solid {t['border']};
                gridline-color: {t['table_grid']};
                selection-background-color: {t['surface_alt']};
            }}
            QHeaderView::section {{
                background-color: {t['table_header_bg']};
                color: {t['accent_text']};
                font-weight: bold;
                border: 1px solid {t['border']};
                padding: 6px;
                font-size: 12px;
            }}
        """)
        self.content_stack.addWidget(self.table_view)

        main_layout.addWidget(self.content_stack, stretch=1)

        self.player_bar = VoiceBottomPlayerBar(self)
        self.player_bar.create_sample_needed.connect(self.generate_voice_sample)
        main_layout.addWidget(self.player_bar)

    def reload_voices(self):
        self.all_voices = self.manager.scan_all_voices()
        self.lbl_total_badge.setText(f"({len(self.all_voices)} Giọng)")
        self.update_filter_pill_counts()
        self.apply_filter()

    def update_filter_pill_counts(self):
        counts = {"all": len(self.all_voices)}
        for code, _, _ in LANG_CATEGORIES:
            if code != "all":
                counts[code] = 0

        for v in self.all_voices:
            c = v["lang_code"]
            if c in counts:
                counts[c] += 1
            else:
                counts["other"] += 1

        t = get_theme_tokens()
        for code, label, accent_color in LANG_CATEGORIES:
            cnt = counts.get(code, 0)
            btn = self.filter_buttons.get(code)
            if btn:
                btn.setText(f"{label} ({cnt})")
                is_active = (code == self.current_lang_filter)
                btn.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {t['accent_bg'] if is_active else t['surface']};
                        color: {accent_color if is_active else t['text_muted']};
                        border: 1px solid {accent_color if is_active else t['border']};
                        border-radius: 6px;
                        padding: 4px 10px;
                        font-weight: {'800' if is_active else '600'};
                        font-size: 11px;
                    }}
                    QPushButton:hover {{
                        border-color: {accent_color};
                        color: {t['text_primary']};
                    }}
                """)

    def on_lang_filter_clicked(self, code: str):
        self.current_lang_filter = code
        for c, btn in self.filter_buttons.items():
            btn.setChecked(c == code)
        self.update_filter_pill_counts()
        self.apply_filter()

    def apply_filter(self):
        search_query = self.txt_search.text().strip().lower()
        lang_filter = self.current_lang_filter

        filtered = []
        for v in self.all_voices:
            if lang_filter != "all" and v["lang_code"] != lang_filter:
                continue
            if search_query:
                combined = f"{v['voice_name']} {v['ref_text']} {v['instruct']} {v['emotion_name']} {v['lang_display']}".lower()
                if search_query not in combined:
                    continue
            filtered.append(v)

        sort_mode = self.cb_sort.currentData()
        if sort_mode == "newest":
            filtered.sort(key=lambda x: x["created_at"], reverse=True)
        elif sort_mode == "oldest":
            filtered.sort(key=lambda x: x["created_at"])
        elif sort_mode == "name_asc":
            filtered.sort(key=lambda x: x["voice_name"].lower())
        elif sort_mode == "name_desc":
            filtered.sort(key=lambda x: x["voice_name"].lower(), reverse=True)
        elif sort_mode == "size":
            filtered.sort(key=lambda x: x["file_size_kb"], reverse=True)
        else:
            filtered.sort(key=lambda x: (0 if x.get("is_preset") else 1))

        self.filtered_voices = filtered
        if self.current_view_mode == "grid":
            self.populate_grid_view()
        else:
            self.populate_table_view()

    def switch_view_mode(self, mode: str):
        self.current_view_mode = mode
        self.btn_mode_grid.setChecked(mode == "grid")
        self.btn_mode_table.setChecked(mode == "table")
        if mode == "grid":
            self.content_stack.setCurrentIndex(0)
            self.populate_grid_view()
        else:
            self.content_stack.setCurrentIndex(1)
            self.populate_table_view()

    def populate_grid_view(self):
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        cols = 3
        for idx, v_data in enumerate(self.filtered_voices):
            card = VoiceCardWidget(v_data)
            card.play_requested.connect(self.on_play_requested)
            card.stop_requested.connect(self.on_stop_requested)
            card.voice_selected.connect(self.on_voice_selected)
            card.edit_requested.connect(self.on_edit_voice)
            card.delete_requested.connect(self.on_delete_voice)
            card.create_sample_requested.connect(self.generate_voice_sample)

            if v_data["voice_name"] == self.active_playing_voice_name:
                card.set_playing(True)
                self.active_playing_card = card

            self.grid_layout.addWidget(card, idx // cols, idx % cols)

        if not self.filtered_voices:
            lbl_empty = QLabel("🔍 Không tìm thấy giọng nào phù hợp với bộ lọc hiện tại.")
            lbl_empty.setStyleSheet("color: #64748b; font-size: 13px; padding: 40px;")
            self.grid_layout.addWidget(lbl_empty, 0, 0, 1, cols, Qt.AlignCenter)

    def populate_table_view(self):
        self.table_view.setRowCount(0)
        self.table_view.setRowCount(len(self.filtered_voices))

        t_tbl = get_theme_tokens()
        for row, v in enumerate(self.filtered_voices):
            v_name = v["voice_name"]
            is_cur_playing = (v_name == self.active_playing_voice_name)
            is_preset = bool(v.get("is_preset"))

            btn_play = QPushButton("⏹ Dừng" if is_cur_playing else "▶ Nghe")
            btn_play.setFixedSize(70, 28)
            btn_play.setCursor(Qt.PointingHandCursor)
            if is_cur_playing:
                btn_play.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {t_tbl['success_bg']};
                        border: 1px solid {t_tbl['success_border']};
                        color: {t_tbl['success_text']};
                        border-radius: 5px;
                        font-weight: 700;
                        font-size: 11px;
                        padding: 0px;
                    }}
                    QPushButton:hover {{
                        background-color: #059669;
                        color: #ffffff;
                    }}
                """)
                btn_play.clicked.connect(self.on_stop_requested)
            else:
                btn_play.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {t_tbl['accent_bg']};
                        border: 1px solid {t_tbl['accent_border']};
                        color: {t_tbl['accent_text']};
                        border-radius: 5px;
                        font-weight: 700;
                        font-size: 11px;
                        padding: 0px;
                    }}
                    QPushButton:hover {{
                        background-color: #2563eb;
                        color: #ffffff;
                    }}
                """)
                btn_play.clicked.connect(lambda _, d=v: self.on_play_requested(d["voice_name"], d["audio_path"]))

            cell_play = QWidget()
            lay_play = QHBoxLayout(cell_play)
            lay_play.setContentsMargins(4, 2, 4, 2)
            lay_play.setAlignment(Qt.AlignCenter)
            lay_play.addWidget(btn_play)
            self.table_view.setCellWidget(row, 0, cell_play)

            it_name = QTableWidgetItem(v_name)
            it_name.setForeground(QColor(t_tbl["accent_text"]))
            font = it_name.font()
            font.setBold(True)
            it_name.setFont(font)
            self.table_view.setItem(row, 1, it_name)

            it_lang = QTableWidgetItem(f"● {v['lang_display']}")
            it_lang.setForeground(QColor(v.get("accent_color", "#38bdf8")))
            it_lang.setTextAlignment(Qt.AlignCenter)
            self.table_view.setItem(row, 2, it_lang)

            if is_preset:
                mode_lbl = "⭐ Preset"
            elif v.get("is_legacy"):
                mode_lbl = "⚠️ Legacy 25Hz"
            elif "cross" in v.get("mix_mode", ""):
                mode_lbl = "Đa Ngữ"
            elif "morph" in v.get("mix_mode", ""):
                mode_lbl = "Morph"
            elif "blend" in v.get("mix_mode", ""):
                mode_lbl = "Blend"
            else:
                mode_lbl = "VieNeu 48k"
            it_mode = QTableWidgetItem(mode_lbl)
            it_mode.setTextAlignment(Qt.AlignCenter)
            self.table_view.setItem(row, 3, it_mode)

            it_ref = QTableWidgetItem(v.get("ref_text", ""))
            it_ref.setToolTip(v.get("ref_text", ""))
            self.table_view.setItem(row, 4, it_ref)

            it_size = QTableWidgetItem("Built-in" if is_preset else f"{v['file_size_kb']} KB")
            it_size.setTextAlignment(Qt.AlignCenter)
            self.table_view.setItem(row, 5, it_size)

            action_widget = QWidget()
            action_lay = QHBoxLayout(action_widget)
            action_lay.setContentsMargins(4, 2, 4, 2)
            action_lay.setSpacing(6)
            action_lay.setAlignment(Qt.AlignCenter)

            btn_use = QPushButton("⚡ Chọn")
            btn_use.setFixedSize(62, 26)
            btn_use.setCursor(Qt.PointingHandCursor)
            btn_use.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7c3aed, stop:1 #2563eb);
                    color: #ffffff;
                    border-radius: 5px;
                    font-weight: 700;
                    font-size: 11px;
                    padding: 0px;
                    border: none;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8b5cf6, stop:1 #3b82f6);
                }
            """)
            btn_use.clicked.connect(lambda _, name=v_name: self.on_voice_selected(name))
            action_lay.addWidget(btn_use)

            btn_ed = QPushButton("✎ Sửa")
            btn_ed.setFixedSize(52, 26)
            btn_ed.setEnabled(not is_preset)
            btn_ed.setCursor(Qt.PointingHandCursor)
            btn_ed.setStyleSheet(f"""
                QPushButton {{
                    background-color: {t_tbl['surface_alt']};
                    border: 1px solid {t_tbl['border']};
                    color: {t_tbl['accent_text']};
                    border-radius: 5px;
                    font-weight: 600;
                    font-size: 11px;
                    padding: 0px;
                }}
            """)
            btn_ed.clicked.connect(lambda _, name=v_name: self.on_edit_voice(name))
            action_lay.addWidget(btn_ed)

            btn_del = QPushButton("✕ Xóa")
            btn_del.setFixedSize(52, 26)
            btn_del.setEnabled(not is_preset)
            btn_del.setCursor(Qt.PointingHandCursor)
            btn_del.setStyleSheet(f"""
                QPushButton {{
                    background-color: {t_tbl['error_bg']};
                    border: 1px solid {t_tbl['error_border']};
                    color: {t_tbl['error_text']};
                    border-radius: 5px;
                    font-weight: 600;
                    font-size: 11px;
                    padding: 0px;
                }}
            """)
            btn_del.clicked.connect(lambda _, name=v_name: self.on_delete_voice(name))
            action_lay.addWidget(btn_del)

            self.table_view.setCellWidget(row, 6, action_widget)

    def on_play_requested(self, voice_name: str, audio_path: Optional[str]):
        if self.active_playing_card:
            self.active_playing_card.set_playing(False)

        self.active_playing_voice_name = voice_name

        for i in range(self.grid_layout.count()):
            w = self.grid_layout.itemAt(i).widget()
            if isinstance(w, VoiceCardWidget) and w.voice_name == voice_name:
                w.set_playing(True)
                self.active_playing_card = w
                break

        if self.current_view_mode == "table":
            self.populate_table_view()

        self.player_bar.play_voice(voice_name, audio_path)

    def on_stop_requested(self):
        if self.active_playing_card:
            self.active_playing_card.set_playing(False)
            self.active_playing_card = None
        self.active_playing_voice_name = ""

        if self.current_view_mode == "table":
            self.populate_table_view()

        self.player_bar.stop_playback()

    def generate_voice_sample(self, voice_name: str):
        if not self.colab_client or not self.colab_client.is_configured():
            QMessageBox.information(
                self,
                "Chưa Kết Nối Colab / Kaggle GPU",
                f"Để tạo file nghe thử 48kHz cho '{voice_name}', vui lòng dán URL và kết nối Google Colab / Kaggle GPU trước!",
            )
            return

        voices_dir = self.manager.get_voices_dir()
        previews_dir = self.manager.get_previews_dir()
        output_wav = os.path.join(previews_dir, _safe_preview_filename(voice_name))

        lang_code, _ = detect_voice_language_robust(voice_name, voices_dir)
        test_sentences = {
            "vi": "Xin chào quý vị! Đây là chất lượng âm thanh 48kHz tự nhiên của VieNeu-TTS v3 Turbo.",
            "en": "Every great journey begins with a single step towards your dream.",
            "ko": "인생은 고요한 마음으로 바라볼 때 비로소 깊은 지혜를 얻게 됩니다.",
            "ja": "人生は川の流れのように、静かに時を刻んでいきます。",
            "zh": "人生如逆旅，唯有内心平静，方能领悟真正的从容。",
        }
        text = test_sentences.get(lang_code, test_sentences["vi"])

        try:
            if is_preset_voice(voice_name):
                prompt_obj = make_preset_prompt_ref(voice_name)
            else:
                pt_path = os.path.join(voices_dir, f"{voice_name}.pt")
                prompt_obj = load_voice_prompt_cached(pt_path)
                if is_legacy_omnivoice_prompt(prompt_obj):
                    QMessageBox.warning(
                        self,
                        "Profile định dạng cũ",
                        f"File giọng '{voice_name}' thuộc định dạng legacy cũ (25Hz) và không thể phát trên VieNeu-TTS (48kHz).\n"
                        "Hãy dùng giọng [Preset] hoặc tạo lại từ file .wav mẫu 3-8s."
                    )
                    return

            audio_np, sr = self.colab_client.generate(
                text=text,
                voice_clone_prompt=prompt_obj,
                generation_config=VieNeuGenerationConfig(temperature=0.80, top_p=0.95, top_k=25, repetition_penalty=1.20),
            )
            if audio_np is not None and len(audio_np) > 0:
                sf.write(output_wav, audio_np, sr or DEFAULT_SAMPLE_RATE)
                self.reload_voices()
                self.on_play_requested(voice_name, output_wav)
            else:
                QMessageBox.warning(self, "Lỗi", "Không nhận được phản hồi âm thanh từ Colab GPU.")
        except Exception as e:
            QMessageBox.critical(self, "Lỗi Colab", f"Lỗi khi tạo mẫu âm thanh: {e}")

    def on_voice_selected(self, voice_name: str):
        self.selected_voice_name = voice_name
        self.voice_applied.emit(voice_name)
        if self.picker_mode:
            self.accept()
        else:
            QMessageBox.information(
                self,
                "Đã Chọn Giọng",
                f"✅ Đã chọn giọng '{voice_name}' cho phiên làm việc hiện tại!"
            )

    def on_edit_voice(self, voice_name: str):
        if is_preset_voice(voice_name):
            return
        target = next((v for v in self.all_voices if v["voice_name"] == voice_name), None)
        if not target:
            return
        dlg = VoiceEditDialog(target, self.manager, self)
        if dlg.exec():
            self.reload_voices()

    def on_delete_voice(self, voice_name: str):
        if is_preset_voice(voice_name):
            return
        ans = QMessageBox.question(
            self,
            "Xác Nhận Xóa Voice",
            f"Bạn có chắc chắn muốn xóa voice profile '{voice_name}' khỏi thư viện?\n"
            "Thao tác này sẽ xóa vĩnh viễn file vector (.pt) và cấu hình kèm theo.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if ans == QMessageBox.Yes:
            if self.active_playing_voice_name == voice_name:
                self.on_stop_requested()
            self.manager.delete_voice(voice_name)
            self.reload_voices()

    def import_voice(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn File Voice Để Nhập",
            "",
            "Voice Files (*.pt *.zip);;PyTorch Vector (*.pt);;Backup Archive (*.zip)"
        )
        if path:
            ok, msg = self.manager.import_voice_file(path)
            if ok:
                QMessageBox.information(self, "Nhập Thành Công", msg)
                self.reload_voices()
            else:
                QMessageBox.warning(self, "Lỗi Nhập Voice", msg)

    def export_voices(self):
        custom_names = [v["voice_name"] for v in self.all_voices if not v.get("is_preset")]
        if not custom_names:
            QMessageBox.information(self, "Thông Báo", "Thư viện hiện chưa có giọng Clone (.pt) tùy chỉnh nào để xuất.")
            return

        target_zip, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu File Sao Lưu Voice",
            os.path.join(os.path.expanduser("~"), "VieNeu_Backup_Voices.zip"),
            "Zip Archive (*.zip)"
        )
        if target_zip:
            ok, msg = self.manager.export_voices_zip(custom_names, target_zip)
            if ok:
                QMessageBox.information(self, "Xuất Thành Công", f"{msg}\nĐường dẫn: {target_zip}")
            else:
                QMessageBox.critical(self, "Lỗi Xuất File", msg)

    def open_voices_folder(self):
        p = self.manager.get_voices_dir()
        if os.path.exists(p):
            if sys.platform == "win32":
                os.startfile(p)
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    def closeEvent(self, event):
        self.player_bar.stop_playback()
        super().closeEvent(event)
