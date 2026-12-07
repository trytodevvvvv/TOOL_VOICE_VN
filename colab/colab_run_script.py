# ==============================================================================
# VIENEU-TTS V3 TURBO ENHANCED · COLAB GPU SERVER (48kHz EN-VI OPTIMIZED)
# ==============================================================================
#@title 🚀 1. CẤU HÌNH HUGGING FACE TOKEN & MODEL VIENEU-TTS
#@markdown 1. Truy cập https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced -> Đăng nhập -> Bấm **"Agree and access repository"**.
#@markdown 2. Tạo Access Token (quyền **Read**) tại https://huggingface.co/settings/tokens rồi dán vào ô `HF_TOKEN` bên dưới (hoặc lưu trong **Colab Secrets** với tên `HF_TOKEN`).
#@markdown 3. Nếu chưa có Token, bật `AUTO_FALLBACK_PUBLIC` để tự chuyển sang bản gốc công khai `pnnbao-ump/VieNeu-TTS-v3-Turbo`.
HF_TOKEN = "" #@param {type:"string"}
MODEL_CHOICE = "blaze-voice-ai/vienue-v3-turbo-enhanced" #@param ["blaze-voice-ai/vienue-v3-turbo-enhanced", "pnnbao-ump/VieNeu-TTS-v3-Turbo"]
AUTO_FALLBACK_PUBLIC = True #@param {type:"boolean"}

# ==============================================================================
# BƯỚC 1: Cài đặt thư viện AI VieNeu-TTS, FastAPI & Cloudflared
# ==============================================================================
!pip install -q fastapi uvicorn pydantic nest-asyncio soundfile scipy pydub librosa safetensors huggingface_hub
!pip install -q vieneu "transformers==4.57.6"
!which espeak-ng > /dev/null 2>&1 || (apt-get -qq update > /dev/null 2>&1 && apt-get -qq install -y espeak-ng > /dev/null 2>&1) || true
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
!dpkg -i cloudflared-linux-amd64.deb > /dev/null 2>&1 || (wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared)

# ==============================================================================
# BƯỚC 2: Đăng nhập Hugging Face & Khởi tạo Model VieNeu-TTS v3 Turbo Enhanced
# ==============================================================================
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import io
import re
import sys
import uuid
import time
import base64
import functools
import shutil
import socket
import threading
import subprocess
import unicodedata
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Dict, Any, Tuple

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import numpy as np
import soundfile as sf
from scipy import signal

try:
    import librosa
except Exception:
    librosa = None

def _resolve_hf_token(explicit_token: str = "") -> str:
    tok = (explicit_token or "").strip()
    if tok:
        return tok
    try:
        from google.colab import userdata
        sec = userdata.get("HF_TOKEN")
        if sec and str(sec).strip():
            return str(sec).strip()
    except Exception:
        pass
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        val = (os.environ.get(env_k) or "").strip()
        if val:
            return val
    return ""

_RESOLVED_HF_TOKEN = _resolve_hf_token(HF_TOKEN)
if _RESOLVED_HF_TOKEN:
    try:
        from huggingface_hub import login as _hf_login
        _hf_login(token=_RESOLVED_HF_TOKEN, add_to_git_credential=False)
        os.environ["HF_TOKEN"] = _RESOLVED_HF_TOKEN
        print("🔐 Đã đăng nhập Hugging Face bằng Token hợp lệ.")
    except Exception as _hf_err:
        print(f"⚠️ Cảnh báo đăng nhập Hugging Face: {_hf_err}")
else:
    print("ℹ️ Chưa nhập HF_TOKEN. Nếu tải repo gated bị chặn (401/403), hệ thống sẽ tự fallback sang repo công khai (nếu bật AUTO_FALLBACK_PUBLIC).")

from vieneu import Vieneu
from vieneu_utils.phonemize_text import (
    phonemize_text_with_emotions,
    normalize_to_chunks_v3_with_gaps,
)
from vieneu_utils.core_utils import (
    join_audio_chunks,
    gaps_to_silence,
    max_expected_frames,
    strip_encoder_pad_frame,
)

SERVER_BUILD_VERSION = "2026.12.07-vieneu-v3-turbo-v5"
PUBLIC_FALLBACK_REPO = "pnnbao-ump/VieNeu-TTS-v3-Turbo"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def _select_safe_dtype() -> str:
    if not torch.cuda.is_available():
        return "float32"
    try:
        major, _minor = torch.cuda.get_device_capability(0)
        # Tesla T4 (sm_75) & P100 (sm_60) không hỗ trợ bfloat16 Tensor Cores -> float32 ổn định nhất
        return "bfloat16" if major >= 8 else "float32"
    except Exception:
        return "float32"

def _detect_optimal_batch_size(gpu_idx: int = 0) -> int:
    if not torch.cuda.is_available():
        return 16
    return 64

TARGET_DTYPE = _select_safe_dtype()
OPT_BATCH_SIZE = _detect_optimal_batch_size(0)
LOADED_MODEL_REPO_ID = MODEL_CHOICE

def _load_vieneu_model(repo_id: str):
    gpu_desc = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"--> Đang nạp VieNeu-TTS v3 Turbo ({repo_id}/update) vào {DEVICE} [{gpu_desc}] | dtype={TARGET_DTYPE} | batch={OPT_BATCH_SIZE}...")
    return Vieneu(
        mode="v3turbo",
        backbone_repo=repo_id,
        model_subfolder="update",
        device=DEVICE,
        dtype=TARGET_DTYPE,
        backend="auto",
        max_batch_size=OPT_BATCH_SIZE,
        babble_retries=2,
    )

try:
    tts = _load_vieneu_model(MODEL_CHOICE)
    LOADED_MODEL_REPO_ID = MODEL_CHOICE
except Exception as _load_err:
    err_str = str(_load_err).lower()
    is_auth_err = any(k in err_str for k in ("401", "403", "gated", "unauthorized", "forbidden", "access"))
    if is_auth_err:
        print("\n" + "!" * 72)
        print(f"❌ KHÔNG THỂ TẢI REPO GATED: {MODEL_CHOICE}")
        print("👉 Hướng dẫn mở khóa chỉ mất 30 giây:")
        print("   1. Mở https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced")
        print("   2. Đăng nhập tài khoản Hugging Face và bấm nút 'Agree and access repository'.")
        print("   3. Vào https://huggingface.co/settings/tokens -> Create new token (chọn Read).")
        print("   4. Dán token vào biến HF_TOKEN (hoặc Colab Secrets tên HF_TOKEN) và chạy lại cell!")
        print("!" * 72 + "\n")
    if AUTO_FALLBACK_PUBLIC and MODEL_CHOICE != PUBLIC_FALLBACK_REPO:
        print(f"🔄 Đang tự động chuyển sang model công khai dự phòng: {PUBLIC_FALLBACK_REPO}...")
        tts = _load_vieneu_model(PUBLIC_FALLBACK_REPO)
        LOADED_MODEL_REPO_ID = PUBLIC_FALLBACK_REPO
    else:
        raise

MODELS = [tts]
VIENEU_SAMPLE_RATE = int(getattr(tts, "sample_rate", 48000) or 48000)
GPU_LOCKS = [threading.RLock()]

# Danh sách Preset Voices tích hợp sẵn
PRESET_VOICES_META = []
DEFAULT_PRESET_VOICE = getattr(tts, "_default_voice", None) or "Minh Quân"
try:
    _raw_presets = tts.list_preset_voices() or []
    _preset_store = getattr(tts, "_preset_voices", {}) or {}
    for _lbl, _vid in _raw_presets:
        _meta = _preset_store.get(_vid, {})
        PRESET_VOICES_META.append({
            "id": _vid,
            "label": _lbl,
            "gender": _meta.get("gender", ""),
            "description": _meta.get("description", ""),
        })
    if PRESET_VOICES_META and not any(x["id"] == DEFAULT_PRESET_VOICE for x in PRESET_VOICES_META):
        DEFAULT_PRESET_VOICE = PRESET_VOICES_META[0]["id"]
except Exception as _pe:
    print(f"⚠️ Cảnh báo đọc danh sách Preset Voices: {_pe}")

print(f"--> ✅ VieNeu-TTS sẵn sàng! Model: {LOADED_MODEL_REPO_ID} | Sample rate: {VIENEU_SAMPLE_RATE} Hz | {len(PRESET_VOICES_META)} giọng Preset.")

_VI_ONSETS = (
    "ngh", "ch", "gh", "gi", "kh", "ng", "nh", "ph", "qu", "th", "tr",
    "b", "c", "d", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x", "",
)
_VI_RHYMES = frozenset(
    "a ac ach ai am an ang anh ao ap at au ay "
    "e ec ech em en eng enh eo ep et eu "
    "i ia ich iec iem ien ieng iep iet ieu im in inh ip it iu "
    "o oa oac oach oai oan oang oanh oap oat oay oc oe oen oeo oi om on ong ooc oong op ot "
    "u ua uan uat uay uc ue uech uenh ui um un ung uo uoc uoi uom uon uong uot uou up ut "
    "uu uy uya uych uyen uyet uynh uyt uyu "
    "y yem yen yet yeu".split()
)
_VI_NO_ACCENT_GUARD = frozenset({
    "sau", "trong", "khi", "qua", "nhung", "song", "hay", "cho", "theo", "tren",
    "ngay", "dem", "sang", "trua", "chieu", "toi", "hom", "mua", "nam", "thang",
    "tuan", "phut", "giay", "hai", "bon", "bay", "tam", "chin", "muoi", "khong",
    "ban", "tin", "san", "may", "lam", "cam", "vua", "cung", "deu", "nhieu", "hon",
    "ngoai", "trung", "bac", "dong", "tay", "chung", "rieng", "truoc", "cua", "voi",
    "tai", "duoi", "khap", "moi", "cac", "duoc", "phai", "thua", "thang", "hoa",
    "ghi", "sut", "bat", "cuu", "phat", "the", "vong", "bang", "hiep", "luot",
    "giai", "cup", "doi", "tuyen", "bong", "nguoi", "cau", "thu", "huan", "luyen",
    "vien", "mon", "hau", "tien", "dao", "chu", "tich", "giam", "doc", "chua",
    "dang", "con", "lai", "nay", "vay", "thi", "roi", "vao", "len", "xuong",
    "son", "van", "tan", "long", "minh", "quang", "hoang", "huy", "tuan", "linh",
    "viet", "cahn", "vff", "vtv", "shb", "pvf", "ha", "noi", "ninh", "binh", "thanh",
})
_FOREIGN_STRICT_OOV_RE = re.compile(
    r"(?i)(?:[fjwz]|aa|ee|oo|ll|ss|tt|ff|rr|ck|tz|sch|sh|zh|(?:[bdfklqrstvxz]|(?<!n)g)$|"
    r"(?:bl|br|cl|cr|dr|fl|fr|gl|gr|pl|pr|sc|sk|sl|sm|sn|sp|st|sw|tw|wr|mp|nd|nt|rk|rt|rs|ld|lt|lv|rv|rg|rn|rm))"
)
_VIENEU_IPA_SAFE_CHARS = frozenset(
    "abdefhijklmnoprstuvwxz"
    "æçðŋɐɑɔɗəɚɛɜɡɣɪɬɲɹɾʃʊʌʒʔʲˈˌː"
    "\u0303\u0329\u032aθᵻ"
)
_ESPEAK_BIN = shutil.which("espeak-ng") or shutil.which("espeak") or ""
_DYNAMIC_EN_IPA_CACHE: Dict[str, Optional[str]] = {}

def _is_vi_syllable(s: str) -> bool:
    low = (s or "").lower()
    if not low or not low.isascii():
        return False
    for onset in _VI_ONSETS:
        if low.startswith(onset) and low[len(onset):] in _VI_RHYMES:
            return True
    return False

def _extract_mid_phoneme(phrase: str, prefix: str = "người", suffix: str = "việt") -> str:
    try:
        p_pre = phonemize_text_with_emotions(prefix).rstrip(".,!?;: ").strip()
        p_suf = phonemize_text_with_emotions(suffix).rstrip(".,!?;: ").strip()
        full = phonemize_text_with_emotions(f"{prefix} {phrase} {suffix}").rstrip(".,!?;: ").strip()
        if p_pre and p_suf and full.startswith(p_pre + " ") and full.endswith(" " + p_suf):
            return full[len(p_pre) + 1 : -len(p_suf) - 1].strip()
    except Exception:
        pass
    return ""

@functools.lru_cache(maxsize=4096)
def _espeak_word_to_sea_ipa(word: str) -> Optional[str]:
    clean_w = re.sub(r"[^A-Za-z']", "", (word or "").strip())
    if not clean_w or not _ESPEAK_BIN:
        return None
    try:
        proc = subprocess.run(
            [_ESPEAK_BIN, "-q", "--ipa", "-v", "en-us", "--", clean_w],
            capture_output=True, text=True, timeout=3,
        )
        raw = " ".join((proc.stdout or "").strip().split())
        if not raw:
            return None
        s = raw.replace("\u0361", "").replace("\u035c", "").replace("\u02d1", "ː")
        s = s.replace("r", "ɹ").replace("g", "ɡ")
        s = re.sub(r"([lmnŋ])\u0329", r"ə\1", s)
        # sea-g2p đặt dấu trọng âm ngay trước nguyên âm hạt nhân thay vì trước phụ âm đầu âm tiết
        s = re.sub(r"([ˈˌ])([pbtdkɡfvθðszʃʒhmnŋlɹjwɾʔ]+)(?=[aeiouæɑɔəɚɛɜɪʊʌᵻɐ])", r"\2\1", s)
        out_tokens = []
        for tok in s.split():
            filtered = "".join(c for c in tok if c in _VIENEU_IPA_SAFE_CHARS)
            if filtered and re.search(r"[aeiouæɑɔəɚɛɜɪʊʌᵻɐ]", filtered):
                out_tokens.append(filtered)
        return " ".join(out_tokens) if out_tokens else None
    except Exception:
        return None

def _resolve_dynamic_en_ipa(raw_w: str) -> Optional[str]:
    lw = (raw_w or "").strip().lower()
    if not lw:
        return None
    if lw in _DYNAMIC_EN_IPA_CACHE:
        return _DYNAMIC_EN_IPA_CACHE[lw]
    res: Optional[str] = None
    mid_en = _extract_mid_phoneme(f"<en>{lw}</en>")
    if mid_en:
        is_oov_split = (" " in mid_en) or bool(re.search(r"[2-6]", mid_en))
        if is_oov_split:
            res = _espeak_word_to_sea_ipa(raw_w)
        else:
            mid_ctx = _extract_mid_phoneme(lw)
            if mid_ctx and mid_ctx != mid_en and bool(re.search(r"[2-6t̪ɗɣɲ]", mid_ctx)):
                res = mid_en
    else:
        res = _espeak_word_to_sea_ipa(raw_w)
    if len(_DYNAMIC_EN_IPA_CACHE) < 8192:
        _DYNAMIC_EN_IPA_CACHE[lw] = res
    return res

_SPORTS_EN_IPA_DICT: Dict[str, str] = {
    "bournemouth": "bˈɔːɹnməθ",
    "seriea": "sˈɛɹiː ˈɑː",
    "serie": "sˈɛɹiː",
    "gtech": "dʒˈiː tˈɛk",
    "maresca": "məɹˈɛskə",
    "enzo": "ˈɛnzoʊ",
    "roefs": "ɹˈuːfs",
    "krosche": "kɹˈoʊʃə",
    "markus": "mˈɑːɹkəs",
    "zaccagni": "zəkˈɑːnji",
    "mattia": "mətˈiːə",
    "ilcorriere": "ˈɪl kˌɔːɹiˈɛɹeɪ",
    "corriere": "kˌɔːɹiˈɛɹeɪ",
    "dello": "dˈɛloʊ",
    "mediaset": "mˈiːdiəsˌɛt",
    "chemsdine": "ʃˈɛmzdiːn",
    "talbi": "tˈɑːlbi",
    "trai hume": "tʃˈeɪ hjˈuːm",
    "hume": "hjˈuːm",
    "jaissle": "jˈaɪsəl",
    "matthias": "mətˈaɪəs",
    "faurand": "fˈɔːɹɑːnd",
    "tounaire": "tuːnˈɛɹ",
    "tournaire": "tuːnˈɛɹ",
    "schlotterbeck": "ʃlˈɑːtɚbˌɛk",
    "veltins": "vˈɛltɪnz",
    "schalke": "ʃˈɑːlkə",
    "tchouameni": "tʃˌuːəmˈeɪni",
    "aurelien": "ɔːɹˈeɪliən",
    "simeone": "sˌɪmiˈoʊni",
    "diego": "diˈeɪɡoʊ",
    "mbappe": "əmbˈɑːpeɪ",
    "kylian": "kˈɪliən",
    "magalhaes": "mˌæɡəlˈaɪʃ",
    "yamal": "jəmˈɑːl",
    "lamine": "ləmˈiːn",
    "raphinha": "ɹəfˈiːnjə",
    "porro": "pˈɔːɹoʊ",
    "pedro": "pˈɛdɹoʊ",
    "lecce": "lˈɛtʃeɪ",
    "celta": "sˈɛltə",
    "vigo": "vˈiːɡoʊ",
    "maradona": "mˌæɹədˈɑːnə",
    "san mames": "sˈæn məmˈɛs",
    "huijsen": "hˈaɪsən",
    "guler": "ɡˈuːlɚ",
    "arda": "ˈɑːɹdə",
    "cunha": "kˈuːnjə",
    "matheus": "mətˈeɪəs",
    "falcone": "fælkˈoʊni",
    "wladimiro": "vlˌædɪmˈɪəɹoʊ",
    "geubbels": "ɡˈɜːbəlz",
    "sheikh mansour": "ʃˈeɪk mænsˈʊɹ",
    "khaldoon": "kældˈuːn",
    "al mubarak": "ˈæl muːbˈɑːɹæk",
    "soriano": "sˌɔːɹiˈɑːnoʊ",
    "ferran": "fɛɹˈɑːn",
    "pearce": "pˈɪəɹs",
    "tebas": "tˈɛbəs",
    "javier": "hˌɑːviˈɛɹ",
    "mctominay": "məktˈɑːmɪneɪ",
    "guehi": "ɡˈeɪhi",
    "caoimhin": "kwˈiːviːn",
    "kelleher": "kˈɛləhɚ",
    "szoboszlai": "sˈoʊbəslˌaɪ",
    "szczesny": "ʃˈɛzni",
    "calhanoglu": "tʃˌælənˈoʊluː",
    "fenerbahce": "fˌɛnɚbˈɑːtʃeɪ",
    "aymeric": "ˈeɪmɚɹɪk",
    "laporte": "ləpˈɔːɹt",
    "diouf": "djˈuːf",
    "malick": "mˈælɪk",
    "thiago": "tiˈɑːɡoʊ",
    "igor": "ˈiːɡɔːɹ",
    "tete": "tˈeɪteɪ",
    "hwang": "hwˈæŋ",
    "livramento": "lˌɪvɹəmˈɛntoʊ",
    "dedic": "dˈɛdɪtʃ",
    "isidor": "ˈɪzɪdˌɔːɹ",
    "kovacic": "kˈɑːvətʃɪtʃ",
    "guirassy": "ɡɪɹˈɑːsi",
    "kobel": "kˈoʊbəl",
    "beier": "bˈaɪɚ",
    "arbeloa": "ˌɑːɹbəlˈoʊə",
    "alvaro": "ˌɑːlvəɹˈoʊ",
    "pochettino": "pˌɑːtʃətˈiːnoʊ",
    "amorim": "ˌɑːmɔːɹˈiːm",
    "cardinale": "kˌɑːɹdɪnˈɑːleɪ",
    "gerry": "dʒˈɛɹi",
    "romano": "ɹəmˈɑːnoʊ",
    "fabrizio": "fəbɹˈɪtsioʊ",
    "allegri": "əlˈɛɡɹi",
    "mancini": "mænsˈiːni",
    "toure": "tˈʊɹeɪ",
    "yaya": "jˈɑːjɑː",
    "de zerbi": "də zˈɜːbi",
    "kudus": "kˈuːduːs",
    "lazio": "lˈɑːtsioʊ",
    "napoli": "nˈæpəli",
    "atalanta": "ˌætəlˈæntə",
    "juventus": "dʒuːvˈɛntəs",
    "bayern": "bˈaɪɚn",
    "munich": "mjˈuːnɪk",
    "dortmund": "dˈɔːɹtmənd",
    "leverkusen": "lˌeɪvɚkjˈuːzən",
    "bundesliga": "bˈʊndəslˌiːɡə",
    "laliga": "lɑː lˈiːɡə",
    "vleague": "vˈiː lˈiːɡ",
    "lpbank": "ˈɛl pˈiː bˈæŋk",
    "emirates": "ˈɛmɪɹəts",
    "etihad": "ˈɛtɪhˌæd",
    "bernabeu": "bˌɜːnəbˈeɪuː",
    "jobe": "dʒˈoʊb",
    "gyokeres": "jˈɔːkəɹɛʃ",
    "kvaratskhelia": "kvˌɑːɹətskˈɛliə",
    "osimhen": "ˌoʊsˈɪmhɛn",
    "chiesa": "kiˈeɪzə",
    "zubimendi": "zˌuːbimˈɛndi",
    "odegaard": "ˈoʊdᵻɡɑːɹd",
    "barca": "bˈɑːɹsə",
    "villarreal": "vˌɪljəɹeɪˈɑːl",
    "sociedad": "soʊsiədˈɑːd",
    "feyenoord": "fˈeɪənɔːɹd",
    "galatasaray": "ɡˌælətˈæsəɹˌaɪ",
    "gavi": "ɡˈɑːvi",
    "uefa": "juːˈeɪfə",
    "fifa": "fˈiːfə",
    "psg": "pˈiː ˈɛs dʒˈiː",
}

def _build_vi_collocation_phoneme_dict() -> Dict[str, str]:
    """Khóa phát âm tiếng Việt chuẩn cho collocation & gộp từ điển IPA tiếng Anh bóng đá."""
    phrases = (
        "so với", "ra sân", "ra mắt", "ra đi", "ra về", "do đó", "hay không",
        "cho biết", "cho thấy", "cho rằng", "cho hay", "san bằng",
        "ban đầu", "ban ngày", "ban tổ chức", "tin rằng", "tin đồn",
        "may mắn", "cam kết", "làm chủ", "cầm hòa",
        "ba ngày", "ba tháng", "ba trận", "ba điểm", "ba bàn", "ba lần",
        "hai đều", "ba đều", "bốn đều",
    )
    out: Dict[str, str] = {}
    for phr in phrases:
        mid = _extract_mid_phoneme(phr)
        if mid:
            out[phr] = mid
    # Chặn rule mặc định của sea-g2p tách Viettel thành 'việt theo'
    p_vt = _extract_mid_phoneme("việt teo")
    if p_vt:
        out["việt theo"] = p_vt
        out["viettel"] = p_vt
    out.update(_SPORTS_EN_IPA_DICT)
    return out

_VI_PHONEME_DICT: Dict[str, str] = _build_vi_collocation_phoneme_dict()
print(f"--> ✅ Đã nạp {len(_VI_PHONEME_DICT)} quy tắc IPA Anh-Việt | espeak-ng: {'ON' if _ESPEAK_BIN else 'OFF'}")

def _prepare_text_and_phonemes(text: str, base_dict: Dict[str, str]) -> Tuple[str, Dict[str, str]]:
    if not text:
        return text, base_dict
    masked: List[str] = []
    def _mask(m):
        masked.append(m.group(0))
        return f"__VNTAG_{len(masked) - 1}__"
    t = re.sub(r"<en>.*?</en>|\[[^\[\]\r\n]+\]", _mask, text, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"\bSerie\s+A\b", "seriea", t, flags=re.IGNORECASE)
    t = re.sub(r"\bLa\s+Liga\b", "laliga", t, flags=re.IGNORECASE)
    t = re.sub(r"\bLPBank\b", "lpbank", t, flags=re.IGNORECASE)
    t = re.sub(r"\bV[-\s]?League\b", "vleague", t, flags=re.IGNORECASE)
    t = re.sub(r"\bIl\s+Corriere\b", "ilcorriere", t, flags=re.IGNORECASE)
    t = re.sub(r"\bVeltins\s*-\s*Arena\b", "veltins arena", t, flags=re.IGNORECASE)
    for idx, orig in enumerate(masked):
        t = t.replace(f"__VNTAG_{idx}__", orig)

    extra_dict = None
    t_no_tags = re.sub(r"<en>.*?</en>|\[[^\[\]\r\n]+\]", " ", t, flags=re.IGNORECASE | re.DOTALL)
    for raw_w in re.findall(r"\b[A-Za-z]{3,}\b", t_no_tags):
        lw = raw_w.lower()
        if lw in base_dict or lw in _VI_NO_ACCENT_GUARD or _is_vi_syllable(lw):
            continue
        if raw_w.isupper() and len(raw_w) <= 5:
            continue
        if not (raw_w[0].isupper() or _FOREIGN_STRICT_OOV_RE.search(lw)):
            continue
        dyn_ipa = _resolve_dynamic_en_ipa(raw_w)
        if dyn_ipa:
            if extra_dict is None:
                extra_dict = dict(base_dict)
            extra_dict[lw] = dyn_ipa
    return t, (extra_dict if extra_dict is not None else base_dict)

# Nạp Whisper ASR độc lập cho Auto-QA L2 & Smart Voice Preparation
_asr_pipe = None
try:
    from transformers import pipeline as _hf_pipeline
    _asr_dev = 0 if torch.cuda.is_available() else -1
    _asr_dt = torch.float16 if torch.cuda.is_available() else torch.float32
    _asr_pipe = _hf_pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        device=_asr_dev,
        torch_dtype=_asr_dt,
    )
    print("--> ✅ Đã nạp Whisper ASR (openai/whisper-small) cho Auto-QA & Khớp lời mẫu.")
except Exception as _asr_init_err:
    print(f"⚠️ Không thể nạp Whisper ASR ({_asr_init_err}); Auto-QA sẽ chạy Lớp 1 kiểm tra ngắt nghỉ.")
    _asr_pipe = None


# ==============================================================================
# XỬ LÝ VĂN BẢN, THẺ BIỂU CẢM & CHUNKING AN TOÀN CHO VIENEU-TTS
# ==============================================================================
MAJOR_SENTENCE_PUNCTUATION = set(".!?。！？\n\r…")
CLAUSE_PUNCTUATION = set(",;:，；：~、·—–")
CLOSING_MARKS = {'"', "'", "）", ")", "]", "}", "》", ">", "」", "』", "】", "”", "’", "〉", "〕"}

ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "rev.", "fr.", "hon.",
    "pres.", "gov.", "capt.", "gen.", "sen.", "rep.", "col.", "maj.", "lt.",
    "co.", "corp.", "inc.", "ltd.", "est.", "dept.", "st.", "ave.", "blvd.", "rd.",
    "i.e.", "e.g.", "vs.", "etc.", "al.", "approx.", "fig.",
    "tp.", "tphcm.", "tx.", "tt.", "q.", "h.", "p.",
    "gs.", "pgs.", "ts.", "ths.", "bs.", "ds.", "kts.", "ls.",
    "tbt.", "bt.", "ct.", "ttg.", "ubnd.", "hđnd.", "nxb.", "v.v.", "vv.",
}

# Map tag cũ/alias -> 3 emotion cues gốc được VieNeu v3 Turbo huấn luyện
VIENEU_TAG_ALIASES = {
    "cuoi": "[cười]",
    "cười": "[cười]",
    "laughter": "[cười]",
    "laugh": "[cười]",
    "chuckle": "[cười]",
    "snicker": "[cười]",
    "tho-dai": "[thở dài]",
    "tho dai": "[thở dài]",
    "thở dài": "[thở dài]",
    "sigh": "[thở dài]",
    "breath": "[thở dài]",
    "hang-giong": "[hắng giọng]",
    "hang giong": "[hắng giọng]",
    "hắng giọng": "[hắng giọng]",
    "clear-throat": "[hắng giọng]",
    "clear throat": "[hắng giọng]",
}

_BRACKET_TAG_RE = re.compile(r"\[([^\]]+)\]")
_PAUSE_PATTERN = re.compile(r"\[pause(?::([0-9.]+)s?)?\]", re.IGNORECASE)

def _normalize_script_tags_for_vieneu(text: str) -> str:
    """Chuẩn hóa tag cảm xúc sang 3 tag chuẩn của VieNeu; giữ nguyên [pause:Xs]; gỡ các tag OmniVoice không tương thích để tránh đọc thành chữ."""
    if not text or "[" not in text:
        return text

    def _sub(m: re.Match) -> str:
        full = m.group(0)
        inner = m.group(1).strip().lower()
        if inner.startswith("pause"):
            return full
        if inner in VIENEU_TAG_ALIASES:
            return VIENEU_TAG_ALIASES[inner]
        # Nếu là tag cảm xúc cũ của OmniVoice (question-ah, confirmation-en, surprise-wa, dissatisfaction-hnn...), gỡ bỏ sạch
        if any(inner.startswith(p) for p in ("question-", "surprise-", "confirmation-", "dissatisfaction-")) or inner in ("xac-nhan", "hoi", "gasp", "wow", "yo", "uh-huh", "yeah", "displeasure", "humph", "ham-huc"):
            return ""
        return full

    cleaned = _BRACKET_TAG_RE.sub(_sub, text)
    return re.sub(r" {2,}", " ", cleaned).strip()

def _is_cjk_kr(text: str) -> bool:
    if not text:
        return False
    return any(
        ('\u3040' <= c <= '\u30ff') or ('\u4e00' <= c <= '\u9fff') or
        ('\u3400' <= c <= '\u4dbf') or ('\uac00' <= c <= '\ud7af')
        for c in text
    )

def _split_into_sentences(text: str) -> List[str]:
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
_KHI_GUARD_PREV = {"trừ", "từ", "ngay", "một", "mỗi", "có", "nhiều", "đôi", "vừa", "đến", "tới", "sau", "trước", "trong"}

def _split_long_clause_safe(cl_str: str, chunk_len: int) -> List[str]:
    if len(cl_str) <= chunk_len:
        return [cl_str]
    best = -1
    low_s = cl_str.lower()
    for conj in VIETNAMESE_CONJUNCTIONS:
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
            if int(0.30 * chunk_len) <= split_pos <= chunk_len and (len(cl_str) - split_pos) >= 20:
                if split_pos > best:
                    best = split_pos
            idx = pos + len(pattern)
    if best != -1:
        return _split_long_clause_safe(cl_str[:best].strip(), chunk_len) + _split_long_clause_safe(cl_str[best:].strip(), chunk_len)
    words = cl_str.split(" ")
    if len(words) <= 1:
        return [cl_str[i:i + chunk_len] for i in range(0, len(cl_str), chunk_len)]
    out, cur = [], []
    cur_len = 0
    for w in words:
        wl = len(w) + (1 if cur else 0)
        if cur and cur_len + wl > chunk_len:
            out.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += wl
    if cur:
        out.append(" ".join(cur))
    return out

def _split_text_for_vieneu(text: str, max_chars: int = 230) -> List[str]:
    """Chia văn bản theo ranh giới câu hoàn chỉnh (nhờ VieNeu hỗ trợ tốt tới 256 ký tự nên hầu hết câu đơn không bị cắt giữa chừng)."""
    if not text or not text.strip():
        return []
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    units = []
    for ln in lines:
        for s in _split_into_sentences(ln):
            if len(s) <= max_chars:
                units.append(s)
            else:
                # Chỉ tách câu quá dài tại dấu phẩy hoặc liên từ an toàn
                clauses, buf = [], []
                for idx, ch in enumerate(s):
                    buf.append(ch)
                    if ch in CLAUSE_PUNCTUATION:
                        if ch == "," and 0 < idx < len(s) - 1 and s[idx - 1].isdigit() and s[idx + 1].isdigit():
                            continue
                        clauses.append("".join(buf).strip())
                        buf = []
                if buf:
                    clauses.append("".join(buf).strip())
                sub_units = []
                for cl in clauses:
                    if not cl:
                        continue
                    sub_units.extend(_split_long_clause_safe(cl, max_chars))
                cur = ""
                for su in sub_units:
                    cand = (cur + " " + su) if cur else su
                    if len(cand) <= max_chars:
                        cur = cand
                    else:
                        if cur:
                            units.append(cur)
                        cur = su
                if cur:
                    units.append(cur)
    return [u for u in units if u]


# ==============================================================================
# LÀM SẠCH MÉP ÂM THANH & TIME-STRETCH (48kHz)
# ==============================================================================
def _clean_lead_in_audio(
    audio: np.ndarray,
    sr: int,
    pre_buffer_s: float = 0.065,
    fade_in_s: float = 0.002,
    speech_rms_thresh: float = 0.0006,
) -> np.ndarray:
    if audio is None or audio.size == 0:
        return audio
    mono = np.abs(np.mean(audio, axis=0) if audio.ndim > 1 else audio)
    frame_len = int(0.020 * sr)
    hop_len = int(0.010 * sr)
    n_frames = (len(mono) - frame_len) // hop_len
    max_search_frames = min(n_frames, int(3.0 * sr / hop_len))
    if max_search_frames <= 0:
        return audio
    energies = np.array([np.sqrt(np.mean(mono[i * hop_len : i * hop_len + frame_len] ** 2)) for i in range(max_search_frames)])
    active = np.where(energies > speech_rms_thresh)[0]
    if active.size == 0:
        return audio
    start_sample = int(active[0]) * hop_len
    cut_idx = max(0, start_sample - int(pre_buffer_s * sr))
    trimmed = audio[cut_idx:].copy() if audio.ndim == 1 else audio[:, cut_idx:].copy()
    fade_len = min(int(fade_in_s * sr), trimmed.shape[-1])
    if fade_len > 0:
        trimmed[..., :fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    return trimmed

def _clean_trailing_audio(
    audio: np.ndarray,
    sr: int,
    post_buffer_s: float = 0.220,
    fade_out_s: float = 0.006,
    speech_rms_thresh: float = 0.0006,
) -> np.ndarray:
    if audio is None or audio.size == 0:
        return audio
    mono = np.abs(np.mean(audio, axis=0) if audio.ndim > 1 else audio)
    frame_len = int(0.020 * sr)
    hop_len = int(0.010 * sr)
    n_frames = (len(mono) - frame_len) // hop_len
    if n_frames <= 0:
        return audio
    energies = np.array([np.sqrt(np.mean(mono[i * hop_len : i * hop_len + frame_len] ** 2)) for i in range(n_frames)])
    active = np.where(energies > speech_rms_thresh)[0]
    if active.size == 0:
        return audio
    speech_end_sample = min(len(mono), (int(active[-1]) + 1) * hop_len + frame_len)
    keep_end_idx = min(len(mono), speech_end_sample + int(0.140 * sr))
    trimmed = audio[:keep_end_idx].copy() if audio.ndim == 1 else audio[:, :keep_end_idx].copy()
    tail_len = trimmed.shape[-1] - speech_end_sample
    fade_len = min(int(fade_out_s * sr), max(0, tail_len))
    if fade_len > 0:
        trimmed[..., -fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    target_len = speech_end_sample + int(post_buffer_s * sr)
    if trimmed.shape[-1] < target_len:
        pad_n = target_len - trimmed.shape[-1]
        pad_z = np.zeros(pad_n, dtype=trimmed.dtype) if trimmed.ndim == 1 else np.zeros((trimmed.shape[0], pad_n), dtype=trimmed.dtype)
        trimmed = np.concatenate([trimmed, pad_z], axis=-1)
    return trimmed

def _apply_speed_stretch(audio_1d: np.ndarray, speed: float, sr: int = 48000) -> np.ndarray:
    """Time-domain WSOLA speech speed scaling (preserves formants & avoids STFT phase-vocoder buzz)."""
    if audio_1d is None or audio_1d.size < 480:
        return audio_1d
    sp = float(speed or 1.0)
    if abs(sp - 1.0) < 0.02:
        return audio_1d
    sp = max(0.55, min(1.60, sp))
    x = np.asarray(audio_1d, dtype=np.float32).reshape(-1)
    n = int(x.size)
    hs = max(128, int(round(0.012 * sr)))   # 12ms half-window (576 @ 48kHz)
    win = hs * 2                            # 24ms symmetric Hann window
    if n < win * 2:
        return x
    search = max(64, int(round(0.008 * sr)))  # +-8ms pitch-period search window
    w = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win, dtype=np.float32) / win)).astype(np.float32)
    ha_nom = sp * hs
    out_len = max(win, int(round(n / sp)) + win)
    out = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)

    out[:win] += x[:win] * w
    wsum[:win] += w
    prev_pos = 0
    out_pos = hs
    k = 1
    while out_pos + win <= out_len:
        nom = int(round(k * ha_nom))
        if nom + win > n:
            break
        nat = prev_pos + hs
        lo = max(0, nom - search)
        hi = min(n - win, nom + search)
        best_pos = nom
        if lo < hi and nat + hs <= n:
            tmpl = x[nat : nat + hs]
            reg = x[lo : hi + hs]
            cc = signal.correlate(reg, tmpl, mode="valid")
            reg_sq = np.cumsum(np.insert(reg.astype(np.float64) * reg.astype(np.float64), 0, 0.0))
            e_reg = reg_sq[hs:] - reg_sq[:-hs]
            score = cc / np.sqrt(np.maximum(e_reg, 1e-12))
            best_pos = lo + int(np.argmax(score))
        out[out_pos : out_pos + win] += x[best_pos : best_pos + win] * w
        wsum[out_pos : out_pos + win] += w
        prev_pos = best_pos
        out_pos += hs
        k += 1

    valid_end = min(out_len, out_pos + hs)
    y = out[:valid_end].copy()
    ws = wsum[:valid_end]
    nz = ws > 1e-2
    y[nz] /= ws[nz]
    y[~nz] = 0.0
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ==============================================================================
# AUTO-QA 2 LỚP CHO VIENEU-TTS 48kHz (SILENCE GATE + WHISPER ASR VERIFIER)
# ==============================================================================
import unicodedata as _qa_unicodedata
from difflib import SequenceMatcher as _QA_SeqMatcher

_QA_VN_DIACRITIC_RE = re.compile(
    r"[àáảãạăằẳẵắặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]"
)
_QA_VN_NUM_WORDS = {
    "không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm",
    "sáu", "bảy", "tám", "chín", "mười", "mươi", "linh", "trăm", "nghìn", "ngàn", "phẩy",
}
_QA_KEY_PROPER_TERMS = {
    "arsenal", "tottenham", "manchester", "united", "city", "liverpool", "chelsea",
    "barcelona", "madrid", "bayern", "munich", "milan", "napoli", "juventus", "inter",
    "everton", "brentford", "newcastle", "sunderland", "atletico", "sevilla", "valencia",
    "dortmund", "schalke", "benfica", "porto", "ajax", "lazio", "atalanta", "roma",
    "fiorentina", "celtic", "london", "paris", "euro", "champions", "bundesliga",
    "serie", "liga", "emirates", "etihad", "anfield", "wembley", "bernabeu", "maradona",
}
_QA_PROPER_ALIASES = {
    "brentford": ("brentford", "brandfort", "brenford", "brenfort"),
    "sunderland": ("sunderland", "sanderlund", "sanderland"),
    "madrid": ("madrid", "madrit", "madid", "madit"),
    "euro": ("euro", "ơ rô", "ơ-rô", "ơro"),
    "london": ("london", "lân đơn", "lần đơn", "luân đôn"),
    "bayern": ("bayern", "bayen", "ba yen"),
    "milan": ("milan", "mi lan"),
    "tottenham": ("tottenham", "totenham", "tót ten ham"),
    "dortmund": ("dortmund", "dotmund", "đót mun", "đọt mun", "đóc mun", "đoọc mun", "đốt mun", "đót mân", "dort mon", "dort mund", "dot mon", "dot man"),
    "schalke": ("schalke", "sanke", "san cơ", "san ke", "shalke", "sao cơ"),
    "serie": ("serie", "seri", "series", "seria"),
    "bournemouth": ("bournemouth", "bornmouth", "bon mot", "bonmouth"),
}
_QA_DRAW_SCORE_MAP = {
    "không": ("không", "0"), "một": ("một", "1"), "hai": ("hai", "2"),
    "ba": ("ba", "3"), "bốn": ("bốn", "4"), "năm": ("năm", "5"),
}

_QA_ORTHO_MAP = (
    ("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("uý", "úy"), ("uỳ", "ùy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
    ("tỉ", "tỷ"),
)

def _qa_norm_vn_orthography(s: str) -> str:
    txt = _qa_unicodedata.normalize("NFC", (s or "").lower())
    for old_f, new_f in _QA_ORTHO_MAP:
        txt = txt.replace(old_f, new_f)
    return txt

def _qa_strip_accents(s: str) -> str:
    decomposed = _qa_unicodedata.normalize("NFKD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if _qa_unicodedata.category(ch) != "Mn")

def _qa_detect_silence_glitches(audio: np.ndarray, sr: int, text: str, min_gap_s: float = 0.52) -> dict:
    """Kiểm duyệt khoảng lặng cho VieNeu v3 Turbo (tôn trọng phẩy/nhịp thở tự nhiên ~0.30-0.46s, chặn đơ giữa cụm >= 0.48s)."""
    if audio is None or audio.size == 0 or sr <= 0:
        return {"passed": False, "gap_count": 0, "max_gap": 0.0, "allowed_gaps": 0, "penalty": 0.50, "reason": "empty_audio"}
    mono = np.mean(audio, axis=0) if audio.ndim > 1 else audio
    mono = np.asarray(mono, dtype=np.float32)
    hop = max(1, int(0.010 * sr))
    flen = max(1, int(0.020 * sr))
    n_frames = (len(mono) - flen) // hop
    if n_frames <= 20:
        return {"passed": True, "gap_count": 0, "max_gap": 0.0, "allowed_gaps": 1, "penalty": 0.0, "reason": ""}
    rms = np.array([np.sqrt(np.mean(mono[i * hop : i * hop + flen] ** 2)) for i in range(n_frames)], dtype=np.float32)
    p95 = float(np.percentile(rms, 95))
    thresh = max(0.004, p95 * 0.055)
    is_sil = rms < thresh
    lead_cut = min(n_frames - 1, int(0.050 * sr / hop))
    trail_cut = max(lead_cut + 1, n_frames - int(0.150 * sr / hop))
    active_idx = np.where(~is_sil)[0]
    if active_idx.size < 5:
        return {"passed": False, "gap_count": 0, "max_gap": 0.0, "allowed_gaps": 0, "penalty": 0.50, "reason": "mostly_silent"}
    span_start = max(lead_cut, int(active_idx[0]))
    span_end = min(trail_cut, int(active_idx[-1]))
    gaps, micro_gaps = [], []
    st = None
    for i in range(span_start, span_end + 1):
        if is_sil[i] and st is None:
            st = i
        elif not is_sil[i] and st is not None:
            gd = (i - st) * 0.010
            if gd >= 0.24:
                micro_gaps.append(round(gd, 3))
            if gd >= min_gap_s:
                gaps.append(round(gd, 3))
            st = None
    clean_t = re.sub(r"</?en>", " ", text or "", flags=re.IGNORECASE).strip()
    sent_parts = [p.strip() for p in re.split(r"[.!?…。！？]+(?=\s+|$)", clean_t) if p.strip()]
    mid_sents = max(0, len(sent_parts) - 1)
    cue_cnt = len(re.findall(r"\[(?:cười|thở dài|hắng giọng|chuckle|sigh|clear throat)\]", clean_t, re.IGNORECASE))
    clause_cnt = sum(1 for c in clean_t if c in ",;:—–、，；：") + cue_cnt
    allowed_gaps = clause_cnt + mid_sents + 1
    max_gap = max(gaps) if gaps else (max(micro_gaps) if micro_gaps else 0.0)
    gaps_034 = [g for g in micro_gaps if g >= 0.34]
    gap_count = len(gaps)
    micro_count = len(micro_gaps)
    passed, reason, penalty = True, "", 0.0
    if gap_count > allowed_gaps:
        passed = False
        reason = f"excess_internal_pauses({gap_count}>{allowed_gaps})"
        penalty = min(0.45, 0.15 * (gap_count - allowed_gaps))
    elif mid_sents == 0 and len(gaps_034) > (clause_cnt + mid_sents):
        passed = False
        extra_g = max(gaps_034)
        reason = f"mid_phrase_pause_no_comma({extra_g:.2f}s)"
        penalty = min(0.40, 0.22 + (extra_g - 0.34))
    elif mid_sents == 0 and clause_cnt == 0 and max_gap >= 0.36:
        passed = False
        reason = f"mid_phrase_pause_no_comma({max_gap:.2f}s)"
        penalty = min(0.40, 0.20 + (max_gap - 0.36))
    elif mid_sents == 0 and clause_cnt == 0 and micro_count >= 4:
        passed = False
        reason = f"choppy_micro_pauses({micro_count})"
        penalty = min(0.35, 0.12 * (micro_count - 2))
    elif mid_sents == 0 and max_gap >= 0.72:
        passed = False
        reason = f"hard_stop_in_sentence({max_gap:.2f}s)"
        penalty = min(0.40, 0.20 + (max_gap - 0.72))
    return {"passed": passed, "gap_count": gap_count, "micro_gap_count": micro_count, "max_gap": max_gap, "allowed_gaps": allowed_gaps, "penalty": round(penalty, 4), "reason": reason}

def _qa_score_asr(expected_text: str, asr_text: str) -> dict:
    exp_clean = re.sub(r"</?en>", " ", expected_text or "", flags=re.IGNORECASE).strip()
    asr_clean = (asr_text or "").strip()
    if not exp_clean:
        return {"passed": True, "score": 1.0, "vn_recall": 1.0, "reasons": []}
    if not asr_clean:
        return {"passed": False, "score": 0.0, "vn_recall": 0.0, "reasons": ["empty_asr"]}
    exp_lower = _qa_norm_vn_orthography(exp_clean)
    asr_lower = _qa_norm_vn_orthography(asr_clean)
    exp_tokens = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", exp_lower)
    asr_tokens = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", asr_lower)
    reasons, penalty = [], 0.0
    exp_consec = {exp_tokens[i] for i in range(1, len(exp_tokens)) if exp_tokens[i] == exp_tokens[i - 1]}
    exp_consec_plain = {
        _qa_strip_accents(exp_tokens[i]).replace("s", "x")
        for i in range(1, len(exp_tokens))
        if _qa_strip_accents(exp_tokens[i]) == _qa_strip_accents(exp_tokens[i - 1])
    }
    stutters = [
        asr_tokens[i]
        for i in range(1, len(asr_tokens))
        if len(asr_tokens[i]) >= 2
        and asr_tokens[i] == asr_tokens[i - 1]
        and asr_tokens[i] not in exp_consec
        and _qa_strip_accents(asr_tokens[i]).replace("s", "x") not in exp_consec_plain
        and not asr_tokens[i].isdigit()
    ]
    if stutters:
        reasons.append(f"stutter_repeat({','.join(stutters[:2])})")
        penalty += 0.38
    if re.search(r"\bphẩy\b", exp_lower) and not re.search(r"\bphẩy\b|\d+[.,]\d+", asr_lower):
        reasons.append("missing_decimal_phay")
        penalty += 0.35
    exp_no_pct = re.sub(r"\bphần\s+trăm\b", "", exp_lower)
    if re.search(r"\btrăm\b", exp_no_pct):
        has_split_year_glitch = bool(re.search(r"\b20\d0\s*[-–]\s*\d{2}\b", asr_lower)) and ("hai nghìn không trăm" in exp_no_pct)
        if not (bool(re.search(r"\btrăm\b|\b\d{3,}\b", asr_lower)) and not has_split_year_glitch):
            reasons.append("missing_hundred_tram")
            penalty += 0.30
    if "hai nghìn không trăm hai mươi" in exp_lower:
        if re.search(r"\b200\d\b", asr_lower) and not re.search(r"\b202\d\b", asr_lower):
            reasons.append("garbled_year(202x)")
            penalty += 0.34
    for m_draw in re.finditer(r"\b(không|một|hai|ba|bốn|năm)\s+đều\b", exp_lower):
        num_w = m_draw.group(1)
        valid_nums = _QA_DRAW_SCORE_MAP.get(num_w, (num_w,))
        num_alt = "|".join(re.escape(v) for v in valid_nums)
        d_digit = valid_nums[-1]
        draw_pat = rf"(?:(?:^|\W)(?:{num_alt})(?:\s*[,.\-]?\s*)(?:đều|điều|đếu)|(?<!\d){re.escape(d_digit)}\s*[-–:]\s*{re.escape(d_digit)}(?!\d))"
        if not re.search(draw_pat, asr_lower):
            reasons.append(f"garbled_score({num_w}_đều)")
            penalty += 0.34
            break
    asr_plain_tokens = [_qa_strip_accents(w) for w in asr_tokens]
    asr_plain_joined = " ".join(asr_plain_tokens)
    asr_plain_bigrams = [f"{asr_plain_tokens[i]} {asr_plain_tokens[i + 1]}" for i in range(len(asr_plain_tokens) - 1)]
    asr_candidates = asr_plain_tokens + asr_plain_bigrams
    garbled_terms, seen_terms = [], set()
    for tok in exp_tokens:
        if tok in _QA_KEY_PROPER_TERMS and tok not in seen_terms:
            seen_terms.add(tok)
            aliases = _QA_PROPER_ALIASES.get(tok, (tok,))
            matched = any(_qa_strip_accents(al.lower()) in asr_plain_joined for al in aliases)
            if not matched and asr_candidates:
                best_sim = max(_QA_SeqMatcher(None, tok, cand.replace(" ", "")).ratio() for cand in asr_candidates)
                if best_sim >= 0.72:
                    matched = True
            if not matched:
                garbled_terms.append(tok)
    if garbled_terms:
        reasons.append(f"garbled_name({','.join(garbled_terms[:2])})")
        penalty += min(0.42, 0.30 + 0.10 * (len(garbled_terms) - 1))
    core_vn = [w for w in exp_tokens if len(w) >= 2 and w not in _QA_VN_NUM_WORDS and not w.isdigit() and _QA_VN_DIACRITIC_RE.search(w)]
    vn_recall = 1.0
    if len(core_vn) >= 4:
        asr_set = set(asr_tokens)
        asr_plain_set = {_qa_strip_accents(w) for w in asr_tokens}
        hits = sum(1.0 if w in asr_set else (0.75 if _qa_strip_accents(w) in asr_plain_set else 0.0) for w in core_vn)
        vn_recall = hits / float(len(core_vn))
        if vn_recall < 0.70:
            reasons.append(f"low_vn_recall({vn_recall:.2f})")
            penalty += min(0.45, (0.70 - vn_recall) * 1.4 + 0.15)
    return {"passed": len(reasons) == 0, "score": max(0.0, round(1.0 - penalty, 4)), "vn_recall": round(vn_recall, 4), "reasons": reasons}

def _qa_prep_audio_16k(audio: np.ndarray, sr: int) -> Optional[dict]:
    if audio is None:
        return None
    arr = np.squeeze(audio)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=0)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size < int(0.25 * sr):
        return None
    if sr == 48000:
        return {"array": signal.resample_poly(arr, 1, 3).astype(np.float32), "sampling_rate": 16000}
    return {"array": arr, "sampling_rate": sr}

class _QAAudioDataset(torch.utils.data.Dataset):
    def __init__(self, items: List[dict]):
        self._items = items
    def __len__(self) -> int:
        return len(self._items)
    def __getitem__(self, idx: int) -> dict:
        return self._items[idx]

def _qa_transcribe_batch(clips: List[Tuple[np.ndarray, int, bool]], batch_size: int = 16) -> List[Optional[str]]:
    out_texts: List[Optional[str]] = [None] * len(clips)
    if _asr_pipe is None or not clips:
        return out_texts
    vi_indices, vi_inputs, en_indices, en_inputs = [], [], [], []
    for idx, (audio, sr, is_vi) in enumerate(clips):
        try:
            inp = _qa_prep_audio_16k(audio, sr)
        except Exception:
            inp = None
        if inp is None:
            continue
        if is_vi:
            vi_indices.append(idx)
            vi_inputs.append(inp)
        else:
            en_indices.append(idx)
            en_inputs.append(inp)

    def _run_group(indices: List[int], inputs: List[dict], lang_vi: bool):
        if not inputs:
            return
        bs = max(1, min(batch_size, len(inputs)))
        ds = _QAAudioDataset(inputs)
        try:
            with GPU_LOCKS[0]:
                if lang_vi:
                    try:
                        res = list(_asr_pipe(ds, batch_size=bs, generate_kwargs={"language": "vietnamese"}))
                    except TypeError:
                        res = list(_asr_pipe(ds, batch_size=bs))
                else:
                    res = list(_asr_pipe(ds, batch_size=bs))
            for idx, item in zip(indices, res):
                out_texts[idx] = str((item or {}).get("text", "")).strip()
        except Exception:
            for idx, inp in zip(indices, inputs):
                try:
                    with GPU_LOCKS[0]:
                        out = _asr_pipe(inp, generate_kwargs={"language": "vietnamese"}) if lang_vi else _asr_pipe(inp)
                    out_texts[idx] = str((out or {}).get("text", "")).strip()
                except Exception:
                    out_texts[idx] = None

    _run_group(vi_indices, vi_inputs, True)
    _run_group(en_indices, en_inputs, False)
    return out_texts

def _qa_evaluate_batch(items_audio_text: List[Tuple[np.ndarray, int, str, bool]], use_asr: bool = True) -> List[dict]:
    if not items_audio_text:
        return []
    l1_list = [_qa_detect_silence_glitches(aud, sr, txt) for aud, sr, txt, _vi in items_audio_text]
    asr_indices, asr_clips = [], []
    if use_asr and _asr_pipe is not None:
        for idx, (aud, sr, txt, is_vi) in enumerate(items_audio_text):
            if is_vi and len((txt or "").strip()) >= 12:
                asr_indices.append(idx)
                asr_clips.append((aud, sr, True))
    asr_map: Dict[int, Optional[str]] = {}
    if asr_clips:
        for idx, asr_txt in zip(asr_indices, _qa_transcribe_batch(asr_clips, batch_size=16)):
            asr_map[idx] = asr_txt
    results = []
    for idx, (_aud, _sr, txt, _is_vi) in enumerate(items_audio_text):
        l1 = l1_list[idx]
        reasons = [l1["reason"]] if (not l1["passed"] and l1["reason"]) else []
        total_penalty = float(l1["penalty"])
        vn_recall = 1.0
        asr_txt = asr_map.get(idx)
        if asr_txt is not None:
            l2 = _qa_score_asr(txt, asr_txt)
            vn_recall = float(l2["vn_recall"])
            if not l2["passed"]:
                reasons.extend(l2["reasons"])
                total_penalty += (1.0 - float(l2["score"]))
        results.append({"passed": len(reasons) == 0, "score": max(0.0, round(1.0 - total_penalty, 4)), "vn_recall": vn_recall, "reasons": reasons})
    return results

def _qa_evaluate_clip(audio: np.ndarray, sr: int, expected_text: str, use_asr: bool = True, is_vi: bool = True) -> dict:
    return _qa_evaluate_batch([(audio, sr, expected_text, is_vi)], use_asr=use_asr)[0]

def _qa_retry_sampling(base_temp: float, base_top_p: float, base_top_k: int, base_rep: float, retry_round: int) -> dict:
    if retry_round == 1:
        return {
            "temperature": round(max(0.35, base_temp - 0.18), 2),
            "top_p": round(max(0.75, min(0.95, base_top_p - 0.05)), 2),
            "top_k": max(15, int(base_top_k)),
            "repetition_penalty": round(min(1.45, base_rep + 0.05), 2),
        }
    if retry_round == 2:
        return {
            "temperature": round(max(0.45, min(0.85, base_temp - 0.05)), 2),
            "top_p": 0.90,
            "top_k": max(15, int(base_top_k) - 5),
            "repetition_penalty": round(base_rep, 2),
        }
    return {
        "temperature": round(min(1.05, base_temp + 0.12), 2),
        "top_p": 0.95,
        "top_k": max(20, int(base_top_k)),
        "repetition_penalty": round(base_rep, 2),
    }


# ==============================================================================
# GIẢI MÃ VOICE PROFILE VIENEU (.PT) HOẶC PRESET VOICE
# ==============================================================================
_VOICE_CACHE = {}

def _resolve_vieneu_voice_dict(voice_b64_or_preset: str = "", preset_voice: str = "", engine_tts: Vieneu = None) -> dict:
    eng = engine_tts or tts
    pv = (preset_voice or "").strip()
    if pv.startswith("preset:"):
        pv = pv[len("preset:"):].strip()
    if pv:
        preset_data = eng.get_preset_voice(pv)
        return {
            "speaker_emb": np.asarray(preset_data["speaker_emb"], dtype=np.float32),
            "codes": strip_encoder_pad_frame(np.asarray(preset_data["codes"], dtype=np.int64)) if preset_data.get("codes") is not None else None,
        }

    raw_s = (voice_b64_or_preset or "").strip()
    if raw_s.startswith("preset:"):
        pid = raw_s[len("preset:"):].strip()
        preset_data = eng.get_preset_voice(pid)
        return {
            "speaker_emb": np.asarray(preset_data["speaker_emb"], dtype=np.float32),
            "codes": strip_encoder_pad_frame(np.asarray(preset_data["codes"], dtype=np.int64)) if preset_data.get("codes") is not None else None,
        }

    if not raw_s:
        preset_data = eng.get_preset_voice(DEFAULT_PRESET_VOICE)
        return {
            "speaker_emb": np.asarray(preset_data["speaker_emb"], dtype=np.float32),
            "codes": strip_encoder_pad_frame(np.asarray(preset_data["codes"], dtype=np.int64)) if preset_data.get("codes") is not None else None,
        }

    sig = (len(raw_s), raw_s[:48], raw_s[-48:])
    if sig in _VOICE_CACHE:
        return _VOICE_CACHE[sig]

    buf = io.BytesIO(base64.b64decode(raw_s))
    obj = torch.load(buf, map_location="cpu", weights_only=False)

    # Phát hiện voice OmniVoice cũ không tương thích
    if not isinstance(obj, dict) or obj.get("format") != "vieneu_v3_voice" or obj.get("speaker_emb") is None:
        if hasattr(obj, "ref_audio_tokens") or (isinstance(obj, dict) and "ref_audio_tokens" in obj):
            raise ValueError(
                "Profile giọng .pt này thuộc định dạng OmniVoice cũ (không có speaker_emb/MOSS 48kHz của VieNeu-TTS). "
                "Vui lòng chọn giọng [Preset] VieNeu-TTS hoặc tạo lại Voice từ file .wav/.mp3 mẫu (3-8 giây) trong Voice Lab!"
            )
        raise ValueError("File voice .pt không hợp lệ cho engine VieNeu-TTS v3 Turbo.")

    spk = obj["speaker_emb"]
    if isinstance(spk, torch.Tensor):
        spk = spk.detach().cpu().numpy()
    codes = obj.get("codes")
    if isinstance(codes, torch.Tensor):
        codes = codes.detach().cpu().numpy()
    parsed = {
        "speaker_emb": np.asarray(spk, dtype=np.float32),
        "codes": strip_encoder_pad_frame(np.asarray(codes, dtype=np.int64)) if codes is not None else None,
    }
    if len(_VOICE_CACHE) > 64:
        _VOICE_CACHE.clear()
    _VOICE_CACHE[sig] = parsed
    return parsed


# ==============================================================================
# BƯỚC 3: FASTAPI SERVER & ASYNC TASK QUEUE
# ==============================================================================
import nest_asyncio
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="VieNeu-TTS v3 Turbo Enhanced Colab Server")

class SynthesisRequest(BaseModel):
    text: str
    voice_clone_prompt_base64: Optional[str] = ""
    preset_voice: Optional[str] = ""
    speed: Optional[float] = 1.0
    temperature: Optional[float] = 0.80
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 25
    repetition_penalty: Optional[float] = 1.20
    use_ref_codes: Optional[bool] = True
    denoise: Optional[bool] = True
    fast_transfer: Optional[bool] = True
    auto_qa: Optional[bool] = True
    supports_binary_stream: Optional[bool] = True
    sentence_pause: Optional[float] = 0.35
    paragraph_pause: Optional[float] = 0.65
    clause_pause: Optional[float] = 0.12
    # Backward-compatible ignored args
    language: Optional[str] = None
    instruct: Optional[str] = None
    duration: Optional[float] = None
    num_step: Optional[int] = 32
    guidance_scale: Optional[float] = 2.0
    t_shift: Optional[float] = 0.1
    layer_penalty_factor: Optional[float] = 5.0
    class_temperature: Optional[float] = 0.0
    position_temperature: Optional[float] = 3.0

class SmartPrepareVoiceRequest(BaseModel):
    ref_audio_base64: str
    ref_audio_ext: Optional[str] = "wav"
    ref_text: Optional[str] = ""
    auto_transcribe: Optional[bool] = True
    smart_trim: Optional[bool] = True
    smart_trim_head: Optional[bool] = True
    smart_trim_tail: Optional[bool] = True
    normalize_rms: Optional[bool] = True
    studio_mastering: Optional[bool] = True

class CreateVoiceRequest(BaseModel):
    ref_audio_base64: str
    ref_audio_ext: Optional[str] = "wav"
    ref_text: Optional[str] = ""
    voice_name: Optional[str] = "voice"
    smart_trim: Optional[bool] = True
    smart_trim_head: Optional[bool] = True
    smart_trim_tail: Optional[bool] = True
    normalize_rms: Optional[bool] = True
    studio_mastering: Optional[bool] = True
    denoise: Optional[bool] = True

class SrtBlock(BaseModel):
    text: str
    start: float
    end: float

class SrtBatchRequest(BaseModel):
    blocks: List[SrtBlock]
    voice_clone_prompt_base64: Optional[str] = ""
    preset_voice: Optional[str] = ""
    speed: Optional[float] = 1.0
    temperature: Optional[float] = 0.80
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 25
    repetition_penalty: Optional[float] = 1.20
    use_ref_codes: Optional[bool] = True
    denoise: Optional[bool] = True
    fast_transfer: Optional[bool] = True
    auto_qa: Optional[bool] = False
    language: Optional[str] = None
    instruct: Optional[str] = None
    num_step: Optional[int] = 32
    guidance_scale: Optional[float] = 2.0
    t_shift: Optional[float] = 0.1
    layer_penalty_factor: Optional[float] = 5.0
    class_temperature: Optional[float] = 0.0
    position_temperature: Optional[float] = 3.0

class StudioBatchItem(BaseModel):
    text: str
    voice_key: str
    preset_voice: Optional[str] = ""
    speed: Optional[float] = 1.0
    instruct: Optional[str] = None

class StudioBatchRequest(BaseModel):
    items: List[StudioBatchItem]
    voices_base64: dict = {}
    temperature: Optional[float] = 0.80
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 25
    repetition_penalty: Optional[float] = 1.20
    use_ref_codes: Optional[bool] = True
    denoise: Optional[bool] = True
    fast_transfer: Optional[bool] = True
    auto_qa: Optional[bool] = True
    language: Optional[str] = None
    num_step: Optional[int] = 32
    guidance_scale: Optional[float] = 2.0
    t_shift: Optional[float] = 0.1
    layer_penalty_factor: Optional[float] = 5.0
    class_temperature: Optional[float] = 0.0
    position_temperature: Optional[float] = 3.0

AUDIO_STORAGE_DIR = "/tmp/vieneu_audio_tasks"
os.makedirs(AUDIO_STORAGE_DIR, exist_ok=True)

TASKS = {}
TASKS_LOCK = threading.Lock()

def _encode_audio_bytes(waveform_int16: np.ndarray, sr: int, fast_transfer: bool = True) -> tuple:
    """Lossless FLAC fast transfer (replaces lossy MP3 so 48kHz clarity stays 100% pure)."""
    if fast_transfer:
        try:
            buf = io.BytesIO()
            sf.write(buf, waveform_int16, sr, format="FLAC", subtype="PCM_16")
            return buf.getvalue(), "flac"
        except Exception:
            pass
    buf = io.BytesIO()
    sf.write(buf, waveform_int16, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "wav"

def _synthesize_batch_reqs(
    eng: Vieneu,
    reqs_list: List[dict],
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    use_ref_codes: bool = True,
) -> List[np.ndarray]:
    """Chạy batch inference trên GPU PyTorch với đệ quy chống OOM."""
    if not reqs_list:
        return []
    batch_eng = eng._get_batch_engine()
    temp_v = max(0.10, min(1.50, float(temperature or 0.80)))
    topp_v = max(0.10, min(1.00, float(top_p or 0.95)))
    topk_v = max(1, min(100, int(top_k or 25)))
    rep_v = max(1.00, min(2.00, float(repetition_penalty or 1.20)))

    def _run_sub(sub_reqs, batch_cap: int = OPT_BATCH_SIZE):
        max_b = max(1, min(int(batch_cap or OPT_BATCH_SIZE), len(sub_reqs)))
        try:
            if batch_eng is not None:
                n = len(sub_reqs)
                phs = []
                for r in sub_reqs:
                    prep_t, eff_d = _prepare_text_and_phonemes(r["text"], _VI_PHONEME_DICT)
                    phs.append(phonemize_text_with_emotions(prep_t, phoneme_dict=eff_d or None))
                order = sorted(range(n), key=lambda i: len(phs[i]))
                wavs = [None] * n
                for i in range(0, n, max_b):
                    idxs = order[i : i + max_b]
                    payload = [{
                        "phonemes": phs[j],
                        "speaker_emb": sub_reqs[j]["speaker_emb"],
                        "ref_codes": sub_reqs[j]["codes"] if use_ref_codes else None,
                        "use_ref_codes": bool(use_ref_codes),
                    } for j in idxs]
                    group_cap = min(420, max(max_expected_frames(phs[j]) for j in idxs))
                    with torch.inference_mode():
                        out_w = batch_eng.generate_batch(
                            payload,
                            temperature=temp_v,
                            top_k=topk_v,
                            top_p=topp_v,
                            repetition_penalty=rep_v,
                            max_new_frames=group_cap,
                        )
                    for j, w in zip(idxs, out_w):
                        wavs[j] = np.asarray(w, dtype=np.float32)
                return wavs
            else:
                out = []
                for r in sub_reqs:
                    prep_t, eff_d = _prepare_text_and_phonemes(r["text"], _VI_PHONEME_DICT)
                    with torch.inference_mode():
                        w = eng.infer(
                            prep_t,
                            voice={"speaker_emb": r["speaker_emb"], "codes": r["codes"]},
                            use_ref_codes=bool(use_ref_codes),
                            temperature=temp_v,
                            top_k=topk_v,
                            top_p=topp_v,
                            repetition_penalty=rep_v,
                            apply_watermark=False,
                            phoneme_dict=eff_d or None,
                        )
                    out.append(np.asarray(w, dtype=np.float32))
                return out
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            if "out of memory" in str(err).lower() and (max_b > 1 or len(sub_reqs) > 1):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if max_b > 1:
                    next_cap = max(1, max_b // 2)
                    print(f"⚠️ [VRAM Safeguard] OOM với batch={max_b} -> hạ batch xuống {next_cap} thử lại...")
                    return _run_sub(sub_reqs, batch_cap=next_cap)
                mid = len(sub_reqs) // 2
                return _run_sub(sub_reqs[:mid], batch_cap=1) + _run_sub(sub_reqs[mid:], batch_cap=1)
            raise

    return _run_sub(reqs_list, batch_cap=OPT_BATCH_SIZE)

def _execute_generate(req: SynthesisRequest, task_id: Optional[str] = None):
    voice_dict = _resolve_vieneu_voice_dict(req.voice_clone_prompt_base64 or "", req.preset_voice or "", tts)
    text_input = _normalize_script_tags_for_vieneu(req.text if isinstance(req.text, str) else str(req.text))

    temp_v = float(req.temperature if req.temperature is not None else 0.80)
    topp_v = float(req.top_p if req.top_p is not None else 0.95)
    topk_v = int(req.top_k if req.top_k is not None else 25)
    rep_v = float(req.repetition_penalty if req.repetition_penalty is not None else 1.20)
    use_rc = bool(req.use_ref_codes if req.use_ref_codes is not None else True)
    sp_v = float(req.speed if req.speed is not None else 1.0)

    def _gen_text_block(block_txt: str) -> np.ndarray:
        if not block_txt.strip():
            return np.zeros(0, dtype=np.float32)
        units = _split_text_for_vieneu(block_txt, max_chars=245)
        if not units:
            units = [block_txt.strip()]
        reqs_b = [{
            "text": u,
            "speaker_emb": voice_dict["speaker_emb"],
            "codes": voice_dict.get("codes"),
        } for u in units]
        with GPU_LOCKS[0]:
            wavs = _synthesize_batch_reqs(tts, reqs_b, temp_v, topp_v, topk_v, rep_v, use_rc)
        if not wavs:
            return np.zeros(0, dtype=np.float32)
        # Tự động QA theo batch cho các câu trong generate dài nếu bật auto_qa
        if getattr(req, "auto_qa", True):
            qa_items = [(raw_w, VIENEU_SAMPLE_RATE, u_txt, bool(_QA_VN_DIACRITIC_RE.search(u_txt))) for u_txt, raw_w in zip(units, wavs)]
            qa_results = _qa_evaluate_batch(qa_items, use_asr=True)
            best_scores = {i: qa_results[i]["score"] for i in range(len(units))}
            failed_idxs = [i for i, qr in enumerate(qa_results) if not qr["passed"]]
            for rr in (1, 2):
                if not failed_idxs:
                    break
                rs = _qa_retry_sampling(temp_v, topp_v, topk_v, rep_v, rr)
                with GPU_LOCKS[0]:
                    cand_wavs = _synthesize_batch_reqs(
                        tts, [reqs_b[i] for i in failed_idxs],
                        rs["temperature"], rs["top_p"], rs["top_k"], rs["repetition_penalty"], use_rc
                    )
                cand_qas = _qa_evaluate_batch(
                    [(cw, VIENEU_SAMPLE_RATE, units[i], bool(_QA_VN_DIACRITIC_RE.search(units[i]))) for i, cw in zip(failed_idxs, cand_wavs)],
                    use_asr=True,
                )
                next_failed = []
                for idx_u, cand_w, cand_qa in zip(failed_idxs, cand_wavs, cand_qas):
                    if cand_qa["score"] > best_scores.get(idx_u, -1.0):
                        wavs[idx_u] = cand_w
                        best_scores[idx_u] = cand_qa["score"]
                    if not cand_qa["passed"]:
                        next_failed.append(idx_u)
                failed_idxs = next_failed
        if len(wavs) == 1:
            return _clean_trailing_audio(_clean_lead_in_audio(wavs[0], VIENEU_SAMPLE_RATE), VIENEU_SAMPLE_RATE)
        # Ghép theo ranh giới câu / đoạn thực tế
        gaps = []
        cursor = 0
        for idx_u in range(len(units) - 1):
            cur_u = units[idx_u].rstrip()
            last_ch = cur_u[-1] if cur_u else ""
            is_para = False
            p1 = block_txt.find(units[idx_u], cursor)
            if p1 != -1:
                p2 = block_txt.find(units[idx_u + 1], p1 + len(units[idx_u]))
                if p2 != -1:
                    between = block_txt[p1 + len(units[idx_u]):p2].replace("\r\n", "\n")
                    if between.count("\n") >= 1:
                        is_para = True
                    cursor = p2
            if is_para:
                gaps.append(float(req.paragraph_pause or 0.65))
            elif last_ch in {".", "!", "?", "…", "。", "！", "？"}:
                gaps.append(float(req.sentence_pause or 0.35))
            else:
                gaps.append(float(req.clause_pause or 0.12))
        joined = join_audio_chunks([np.asarray(w, dtype=np.float32) for w in wavs], VIENEU_SAMPLE_RATE, silence_ps=gaps)
        return np.asarray(joined, dtype=np.float32)

    if _PAUSE_PATTERN.search(text_input):
        segments, last_end = [], 0
        for m in _PAUSE_PATTERN.finditer(text_input):
            s_i, e_i = m.span()
            seg_txt = text_input[last_end:s_i].strip()
            try:
                p_dur = max(0.05, min(10.0, float(m.group(1) or 0.5)))
            except ValueError:
                p_dur = 0.5
            if seg_txt:
                segments.append((seg_txt, p_dur))
            elif segments:
                segments[-1] = (segments[-1][0], segments[-1][1] + p_dur)
            else:
                segments.append(("", p_dur))
            last_end = e_i
        if last_end < len(text_input):
            tr = text_input[last_end:].strip()
            if tr:
                segments.append((tr, 0.0))
        parts = []
        for s_i, (stxt, pdur) in enumerate(segments):
            if stxt:
                saud = _gen_text_block(stxt)
                if saud.size > 0:
                    parts.append(saud)
            if pdur > 0 and (s_i < len(segments) - 1 or not stxt):
                parts.append(np.zeros(int(pdur * VIENEU_SAMPLE_RATE), dtype=np.float32))
        merged = np.concatenate(parts) if parts else np.zeros(int(0.1 * VIENEU_SAMPLE_RATE), dtype=np.float32)
    else:
        merged = _gen_text_block(text_input)

    merged = _apply_speed_stretch(merged, sp_v)
    merged = _clean_lead_in_audio(merged, VIENEU_SAMPLE_RATE, pre_buffer_s=0.065, fade_in_s=0.002)
    merged = _clean_trailing_audio(merged, VIENEU_SAMPLE_RATE, post_buffer_s=0.220, fade_out_s=0.006)
    waveform_int16 = np.clip(merged.squeeze() * 32767.0, -32768, 32767).astype(np.int16)

    audio_bytes, file_ext = _encode_audio_bytes(waveform_int16, VIENEU_SAMPLE_RATE, fast_transfer=bool(getattr(req, "fast_transfer", True)))
    file_size = len(audio_bytes)
    res = {
        "success": True,
        "format": file_ext,
        "sampling_rate": VIENEU_SAMPLE_RATE,
        "file_size": file_size,
        "duration": float(len(waveform_int16)) / float(VIENEU_SAMPLE_RATE),
    }
    if task_id:
        file_path = os.path.join(AUDIO_STORAGE_DIR, f"{task_id}.{file_ext}")
        try:
            with open(file_path, "wb") as f:
                f.write(audio_bytes)
            res["download_url"] = f"/task_download/{task_id}"
            res["_file_path"] = file_path
        except Exception:
            pass
        if not getattr(req, "supports_binary_stream", False) or file_size < 200 * 1024 or "_file_path" not in res:
            res["audio_base64"] = base64.b64encode(audio_bytes).decode("utf-8")
    else:
        res["audio_base64"] = base64.b64encode(audio_bytes).decode("utf-8")
    return res

def _execute_srt_batch(req: SrtBatchRequest):
    voice_dict = _resolve_vieneu_voice_dict(req.voice_clone_prompt_base64 or "", req.preset_voice or "", tts)
    blocks = req.blocks
    temp_v = float(req.temperature if req.temperature is not None else 0.80)
    topp_v = float(req.top_p if req.top_p is not None else 0.95)
    topk_v = int(req.top_k if req.top_k is not None else 25)
    rep_v = float(req.repetition_penalty if req.repetition_penalty is not None else 1.20)
    use_rc = bool(req.use_ref_codes if req.use_ref_codes is not None else True)
    sp_v = float(req.speed if req.speed is not None else 1.0)
    fast_tf = bool(getattr(req, "fast_transfer", True))

    reqs_all = [{
        "text": _normalize_script_tags_for_vieneu(b.text or "").strip() or ".",
        "speaker_emb": voice_dict["speaker_emb"],
        "codes": voice_dict.get("codes"),
    } for b in blocks]

    with GPU_LOCKS[0]:
        wavs = _synthesize_batch_reqs(tts, reqs_all, temp_v, topp_v, topk_v, rep_v, use_rc)

    results = []
    for blk, raw_w in zip(blocks, wavs):
        w = _clean_trailing_audio(_clean_lead_in_audio(raw_w, VIENEU_SAMPLE_RATE, pre_buffer_s=0.045, fade_in_s=0.002), VIENEU_SAMPLE_RATE, post_buffer_s=0.080, fade_out_s=0.004)
        w = _apply_speed_stretch(w, sp_v)
        # Căn khớp thời lượng phụ đề SRT tự động nếu câu đọc hơi dài hơn slot
        target_dur = max(0.35, float(blk.end) - float(blk.start))
        cur_dur = float(len(w)) / float(VIENEU_SAMPLE_RATE)
        if cur_dur > target_dur * 1.04:
            fit_rate = min(1.50, cur_dur / max(0.30, target_dur - 0.04))
            w = _apply_speed_stretch(w, fit_rate)
        w_int16 = np.clip(w.squeeze() * 32767.0, -32768, 32767).astype(np.int16)
        b_bytes, _ = _encode_audio_bytes(w_int16, VIENEU_SAMPLE_RATE, fast_transfer=fast_tf)
        results.append({"audio_base64": base64.b64encode(b_bytes).decode("utf-8")})

    return {"success": True, "results": results, "sampling_rate": VIENEU_SAMPLE_RATE}

def _execute_studio_batch(req: StudioBatchRequest):
    """
    Xử lý song song chuyên biệt cho chế độ Tách lẻ từng câu & Multi-speaker Studio với batch chuẩn hóa (64 trên GPU / 16 trên CPU).
    """
    voices_map: Dict[str, dict] = {}
    if req.voices_base64:
        for vk, v_b64 in req.voices_base64.items():
            if v_b64:
                voices_map[vk] = _resolve_vieneu_voice_dict(v_b64, "", tts)

    items = req.items
    studio_batch_size = OPT_BATCH_SIZE
    total_items = len(items)
    results = [None] * total_items

    temp_v = float(req.temperature if req.temperature is not None else 0.80)
    topp_v = float(req.top_p if req.top_p is not None else 0.95)
    topk_v = int(req.top_k if req.top_k is not None else 25)
    rep_v = float(req.repetition_penalty if req.repetition_penalty is not None else 1.20)
    use_rc = bool(req.use_ref_codes if req.use_ref_codes is not None else True)
    fast_tf = bool(getattr(req, "fast_transfer", True))

    def _get_item_voice(it: StudioBatchItem) -> dict:
        if it.voice_key in voices_map:
            return voices_map[it.voice_key]
        pv = getattr(it, "preset_voice", "") or ""
        if pv:
            v = _resolve_vieneu_voice_dict("", pv, tts)
            voices_map[it.voice_key] = v
            return v
        if str(it.voice_key).startswith("preset:"):
            v = _resolve_vieneu_voice_dict(str(it.voice_key), "", tts)
            voices_map[it.voice_key] = v
            return v
        return _resolve_vieneu_voice_dict("", DEFAULT_PRESET_VOICE, tts)

    flat_units = []
    item_subtexts: Dict[int, List[str]] = {}
    item_speeds: Dict[int, float] = {}
    item_voices: Dict[int, dict] = {}
    special_indices = []

    for idx, it in enumerate(items):
        norm_t = _normalize_script_tags_for_vieneu(it.text or "").strip()
        if not norm_t:
            results[idx] = {"audio_base64": ""}
            continue
        if _PAUSE_PATTERN.search(norm_t):
            special_indices.append(idx)
            continue
        vdict = _get_item_voice(it)
        item_voices[idx] = vdict
        item_speeds[idx] = float(it.speed or 1.0)
        # Chỉ tách khi vượt quá khung an toàn 230 ký tự của VieNeu -> câu bình thường chạy nguyên khối siêu tự nhiên
        if len(norm_t) <= 245:
            chunks = [norm_t]
        else:
            chunks = _split_text_for_vieneu(norm_t, max_chars=230) or [norm_t]
        item_subtexts[idx] = chunks
        for sub_i, ch_txt in enumerate(chunks):
            flat_units.append({
                "orig_idx": idx,
                "sub_idx": sub_i,
                "text": ch_txt,
                "speaker_emb": vdict["speaker_emb"],
                "codes": vdict.get("codes"),
            })

    qa_warnings_map = {}
    if item_subtexts:
        item_chunk_audios = {idx: [None] * len(chs) for idx, chs in item_subtexts.items()}
        for b_start in range(0, len(flat_units), studio_batch_size):
            batch_u = flat_units[b_start : b_start + studio_batch_size]
            with GPU_LOCKS[0]:
                wavs = _synthesize_batch_reqs(tts, batch_u, temp_v, topp_v, topk_v, rep_v, use_rc)
            for u_info, raw_aud in zip(batch_u, wavs):
                item_chunk_audios[u_info["orig_idx"]][u_info["sub_idx"]] = raw_aud

        # Auto-QA 2 Lớp (Silence Gate + Whisper ASR Batch)
        if getattr(req, "auto_qa", True) and flat_units:
            best_scores, best_reasons, failed_queue = {}, {}, []
            qa_inputs = [
                (item_chunk_audios[u_info["orig_idx"]][u_info["sub_idx"]], VIENEU_SAMPLE_RATE, u_info["text"], bool(_QA_VN_DIACRITIC_RE.search(u_info["text"])))
                for u_info in flat_units
            ]
            qa_res_list = _qa_evaluate_batch(qa_inputs, use_asr=True)
            for u_info, qa_res in zip(flat_units, qa_res_list):
                oi, si = u_info["orig_idx"], u_info["sub_idx"]
                is_vi_u = bool(_QA_VN_DIACRITIC_RE.search(u_info["text"]))
                best_scores[(oi, si)] = qa_res["score"]
                best_reasons[(oi, si)] = list(qa_res.get("reasons", []))
                if not qa_res["passed"]:
                    failed_queue.append((u_info, qa_res, is_vi_u))

            initial_fail_cnt = len(failed_queue)
            fixed_cnt = 0
            for retry_round in (1, 2, 3):
                if not failed_queue:
                    break
                sample_rs = ", ".join(r["reasons"][0] for _, r, _ in failed_queue[:3] if r["reasons"])
                print(f"🛡️ [Auto-QA VieNeu] Vòng {retry_round}: phát hiện {len(failed_queue)} câu lỗi ({sample_rs}) -> tự động đọc lại...")
                rs = _qa_retry_sampling(temp_v, topp_v, topk_v, rep_v, retry_round)
                retry_u = [u_info for u_info, _q, _v in failed_queue]
                next_failed = []
                for b_s in range(0, len(retry_u), studio_batch_size):
                    sub_r = retry_u[b_s : b_s + studio_batch_size]
                    sub_meta = failed_queue[b_s : b_s + studio_batch_size]
                    with GPU_LOCKS[0]:
                        retried = _synthesize_batch_reqs(
                            tts, sub_r,
                            rs["temperature"], rs["top_p"], rs["top_k"], rs["repetition_penalty"], use_rc
                        )
                    retried_qas = _qa_evaluate_batch(
                        [(new_aud, VIENEU_SAMPLE_RATE, u_orig["text"], is_vi_u) for (u_orig, _pq, is_vi_u), new_aud in zip(sub_meta, retried)],
                        use_asr=True,
                    )
                    for (u_orig, _prev_q, is_vi_u), new_aud, new_qa in zip(sub_meta, retried, retried_qas):
                        oi, si = u_orig["orig_idx"], u_orig["sub_idx"]
                        if new_qa["score"] > best_scores.get((oi, si), -1.0):
                            item_chunk_audios[oi][si] = new_aud
                            best_scores[(oi, si)] = new_qa["score"]
                            best_reasons[(oi, si)] = list(new_qa.get("reasons", []))
                        if new_qa["passed"]:
                            fixed_cnt += 1
                        else:
                            next_failed.append((u_orig, new_qa, is_vi_u))
                failed_queue = next_failed

            for u_orig, _last_q, _v in failed_queue:
                oi, si = u_orig["orig_idx"], u_orig["sub_idx"]
                sc = float(best_scores.get((oi, si), 0.0))
                rs_list = list(best_reasons.get((oi, si), []))
                if oi not in qa_warnings_map or sc < qa_warnings_map[oi]["score"]:
                    qa_warnings_map[oi] = {"index": oi, "score": sc, "reasons": rs_list}
            if initial_fail_cnt > 0:
                rem_msg = ""
                if qa_warnings_map:
                    rem_msg = " | Gợi ý nghe lại: " + ", ".join(f"#{k + 1}" for k in sorted(qa_warnings_map))
                print(f"✅ [Auto-QA VieNeu] Hoàn tất kiểm duyệt: đã tự sửa sạch {fixed_cnt}/{initial_fail_cnt} câu lỗi.{rem_msg}")

        for idx, sub_auds in item_chunk_audios.items():
            sub_txts = item_subtexts[idx]
            if len(sub_auds) == 1:
                stitched = np.asarray(sub_auds[0], dtype=np.float32)
            else:
                sil_ps = [
                    0.35 if (t.rstrip()[-1:] in {".", "!", "?", "…"}) else 0.14
                    for t in sub_txts[:-1]
                ]
                stitched = np.asarray(join_audio_chunks([np.asarray(a, dtype=np.float32) for a in sub_auds], VIENEU_SAMPLE_RATE, silence_ps=sil_ps), dtype=np.float32)
            stitched = _clean_lead_in_audio(stitched, VIENEU_SAMPLE_RATE, pre_buffer_s=0.065, fade_in_s=0.002)
            stitched = _clean_trailing_audio(stitched, VIENEU_SAMPLE_RATE, post_buffer_s=0.220, fade_out_s=0.006)
            stitched = _apply_speed_stretch(stitched, item_speeds.get(idx, 1.0))
            w_i16 = np.clip(stitched.squeeze() * 32767.0, -32768, 32767).astype(np.int16)
            b_bytes, _ = _encode_audio_bytes(w_i16, VIENEU_SAMPLE_RATE, fast_transfer=fast_tf)
            results[idx] = {"audio_base64": base64.b64encode(b_bytes).decode("utf-8")}

    # Xử lý câu có [pause:Xs]
    for orig_i in special_indices:
        it = items[orig_i]
        v_raw = req.voices_base64.get(it.voice_key, "") if req.voices_base64 else ""
        s_req = SynthesisRequest(
            text=it.text,
            voice_clone_prompt_base64=v_raw,
            preset_voice=getattr(it, "preset_voice", "") or "",
            speed=float(it.speed or 1.0),
            temperature=temp_v,
            top_p=topp_v,
            top_k=topk_v,
            repetition_penalty=rep_v,
            use_ref_codes=use_rc,
            fast_transfer=fast_tf,
            auto_qa=getattr(req, "auto_qa", True),
            supports_binary_stream=False,
        )
        s_res = _execute_generate(s_req)
        results[orig_i] = {"audio_base64": s_res.get("audio_base64", "")}

    qa_warnings_list = [qa_warnings_map[k] for k in sorted(qa_warnings_map)]
    return {
        "success": True,
        "results": results,
        "sampling_rate": VIENEU_SAMPLE_RATE,
        "qa_warnings": qa_warnings_list,
    }


# ==============================================================================
# XỬ LÝ VOICE SAMPLE (3-8 GIÂY, MASTERING, WHISPER ASR & ENCODE VIENEU)
# ==============================================================================
def apply_studio_vocal_mastering(data: np.ndarray, sr: int) -> np.ndarray:
    if len(data) == 0:
        return data
    y = data.astype(np.float64)
    nyq = 0.5 * sr
    sos_hp = signal.butter(2, min(65.0, nyq * 0.5) / nyq, btype="highpass", output="sos")
    y = signal.sosfilt(sos_hp, y)

    def biquad_peaking(x, f0, gain_db, q=1.0):
        if f0 >= nyq * 0.92:
            return x
        w0 = 2 * np.pi * f0 / sr
        alpha = np.sin(w0) / (2 * q)
        A = 10.0 ** (gain_db / 40.0)
        b0, b1, b2 = 1.0 + alpha * A, -2.0 * np.cos(w0), 1.0 - alpha * A
        a0, a1, a2 = 1.0 + alpha / A, -2.0 * np.cos(w0), 1.0 - alpha / A
        return signal.lfilter([b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0], x)

    def biquad_lowshelf(x, f0, gain_db):
        if f0 >= nyq * 0.9:
            return x
        w0 = 2 * np.pi * f0 / sr
        A = 10.0 ** (gain_db / 40.0)
        alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)
        cw = np.cos(w0)
        sa = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cw + sa)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
        b2 = A * ((A + 1.0) - (A - 1.0) * cw - sa)
        a0 = (A + 1.0) + (A - 1.0) * cw + sa
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
        a2 = (A + 1.0) + (A - 1.0) * cw - sa
        return signal.lfilter([b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0], x)

    def biquad_highshelf(x, f0, gain_db):
        if f0 >= nyq * 0.92:
            return x
        w0 = 2 * np.pi * f0 / sr
        A = 10.0 ** (gain_db / 40.0)
        alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)
        cw = np.cos(w0)
        sa = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cw + sa)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
        b2 = A * ((A + 1.0) + (A - 1.0) * cw - sa)
        a0 = (A + 1.0) - (A - 1.0) * cw + sa
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
        a2 = (A + 1.0) - (A - 1.0) * cw - sa
        return signal.lfilter([b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0], x)

    y = biquad_lowshelf(y, min(150.0, nyq * 0.4), 2.5)
    y = biquad_peaking(y, min(450.0, nyq * 0.5), -1.8, q=1.2)
    y = biquad_peaking(y, min(3300.0, nyq * 0.8), 2.2, q=1.1)
    if nyq > 8000:
        y = biquad_highshelf(y, min(10500.0, nyq * 0.88), 1.8)
    if nyq > 7200:
        y = biquad_peaking(y, 6800.0, -1.8, q=2.0)
    rms = float(np.sqrt(np.mean(y**2)))
    if rms > 1e-4:
        y = y * (0.085 / rms)
    if np.max(np.abs(y)) > 0.92:
        y = 0.92 * np.tanh(y / 0.92)
    return y.astype(np.float32)

def _smart_process_audio_and_align(
    raw_bytes: bytes,
    ext: str = "wav",
    user_text: str = "",
    smart_trim: bool = True,
    smart_trim_head: bool = True,
    smart_trim_tail: bool = True,
    auto_transcribe: bool = True,
    normalize_rms: bool = True,
    studio_mastering: bool = True,
):
    import tempfile
    tmp_path = None
    try:
        ext = (ext or "wav").lower()
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as f:
            f.write(raw_bytes)
            tmp_path = f.name
        try:
            data, sr = sf.read(tmp_path, dtype="float32")
        except Exception:
            if librosa is None:
                raise
            data, sr = librosa.load(tmp_path, sr=None, mono=True)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        data = np.asarray(data, dtype=np.float32)
        orig_duration = float(len(data) / sr)

        # VieNeu-TTS v3 Turbo khuyến nghị clip mẫu 3-8 giây sạch
        transcribed_text = user_text.strip() if user_text else ""
        cutoff_head_sec, cutoff_tail_sec = 0.0, 0.0
        first_word_start, last_word_end = 0.0, min(orig_duration, 8.0)

        if (auto_transcribe or not transcribed_text or (smart_trim and orig_duration > 8.0)) and _asr_pipe is not None:
            try:
                asr_horizon = min(orig_duration, 12.0)
                sub_asr = data[: int(asr_horizon * sr)]
                if sr != 16000 and librosa is not None:
                    sub_16k = librosa.resample(sub_asr, orig_sr=sr, target_sr=16000)
                    sr_in = 16000
                else:
                    sub_16k, sr_in = sub_asr, sr
                try:
                    asr_res = _asr_pipe({"array": sub_16k, "sampling_rate": sr_in}, return_timestamps="word", generate_kwargs={"language": "vietnamese"})
                except TypeError:
                    asr_res = _asr_pipe({"array": sub_16k, "sampling_rate": sr_in}, return_timestamps="word")
                if isinstance(asr_res, dict):
                    full_asr_txt = (asr_res.get("text") or "").strip()
                    chunks = asr_res.get("chunks") or []
                    if chunks:
                        first_idx = 0
                        if len(chunks) > 1:
                            t0, t1 = chunks[0].get("timestamp"), chunks[1].get("timestamp")
                            if t0 and t1 and t0[0] is not None and t0[1] is not None and t1[0] is not None:
                                if (t0[1] - t0[0]) < 0.22 and (t1[0] - t0[1]) > 0.22:
                                    first_idx = 1
                        tf = chunks[first_idx].get("timestamp")
                        if tf and tf[0] is not None:
                            first_word_start = float(tf[0])

                        window_start = max(0.0, first_word_start - 0.06) if (smart_trim and smart_trim_head and first_word_start > 0.15) else 0.0
                        max_allowed_end = min(orig_duration, window_start + 7.82)
                        valid_chunks = []
                        for c_item in chunks[first_idx:]:
                            ts = c_item.get("timestamp")
                            c_end = float(ts[1]) if (ts and len(ts) >= 2 and ts[1] is not None) else None
                            if c_end is not None and c_end <= max_allowed_end:
                                valid_chunks.append(c_item)
                            elif c_end is not None and c_end > max_allowed_end:
                                break

                        if orig_duration > max_allowed_end and len(valid_chunks) >= 4:
                            pause_cut_idx = -1
                            for ci in range(len(valid_chunks) - 1):
                                cur_ts = valid_chunks[ci].get("timestamp")
                                nxt_ts = valid_chunks[ci + 1].get("timestamp")
                                if cur_ts and nxt_ts and cur_ts[1] is not None and nxt_ts[0] is not None:
                                    dur_so_far = float(cur_ts[1]) - window_start
                                    gap = float(nxt_ts[0]) - float(cur_ts[1])
                                    if dur_so_far >= 5.6 and gap >= 0.28:
                                        pause_cut_idx = ci
                            if pause_cut_idx >= 0 and len(valid_chunks) < len(chunks[first_idx:]):
                                valid_chunks = valid_chunks[: pause_cut_idx + 1]

                        if valid_chunks:
                            tl = valid_chunks[-1].get("timestamp")
                            if tl and len(tl) >= 2 and tl[1] is not None:
                                last_word_end = float(tl[1])
                            if not transcribed_text:
                                if len(valid_chunks) < len(chunks):
                                    transcribed_text = "".join(str(c.get("text") or "") for c in valid_chunks).strip()
                                else:
                                    transcribed_text = full_asr_txt
                        elif not transcribed_text:
                            transcribed_text = full_asr_txt
                    elif not transcribed_text:
                        transcribed_text = full_asr_txt
            except Exception as _ae:
                print(f"ASR word timestamp notice: {_ae}")

        cut_cap = min(orig_duration, max(first_word_start, 0.0) + 7.95 if orig_duration > 8.0 else 8.0)
        trimmed = data[: int(cut_cap * sr)].copy()
        if orig_duration > 1.0:
            s_idx = 0
            e_idx = len(trimmed)
            if smart_trim and smart_trim_tail and last_word_end + 0.12 < len(trimmed) / sr - 0.05:
                e_idx = int((last_word_end + 0.12) * sr)
                cutoff_tail_sec = max(0.0, (len(data) - e_idx) / sr)
            if smart_trim and smart_trim_head and first_word_start > 0.15:
                ts_start = max(0.0, first_word_start - 0.06)
                if ts_start > 0.10 and ts_start < (e_idx / sr) - 1.0:
                    s_idx = int(ts_start * sr)
                    cutoff_head_sec = s_idx / sr
            if s_idx > 0 or e_idx < len(trimmed):
                trimmed = trimmed[s_idx:e_idx]
            fl = int(0.015 * sr)
            if len(trimmed) > fl * 2:
                trimmed[:fl] *= np.linspace(0.0, 1.0, fl, dtype=np.float32)
                trimmed[-fl:] *= np.linspace(1.0, 0.0, fl, dtype=np.float32)

        if studio_mastering:
            trimmed = apply_studio_vocal_mastering(trimmed, sr)
        elif normalize_rms:
            rms = float(np.sqrt(np.mean(trimmed**2)))
            if rms > 1e-4:
                trimmed = np.clip(trimmed * (0.085 / rms), -0.99, 0.99)

        final_dur = float(len(trimmed) / sr)
        out_buf = io.BytesIO()
        sf.write(out_buf, trimmed.astype(np.float32), sr, format="WAV")
        clean_b64 = base64.b64encode(out_buf.getvalue()).decode("utf-8")
        return {
            "success": True,
            "ref_text": transcribed_text,
            "clean_audio_base64": clean_b64,
            "original_duration": round(orig_duration, 2),
            "trimmed_duration": round(final_dur, 2),
            "cutoff_removed_sec": round(cutoff_head_sec + cutoff_tail_sec, 2),
            "cutoff_head_sec": round(cutoff_head_sec, 2),
            "cutoff_tail_sec": round(cutoff_tail_sec, 2),
            "word_count": len(transcribed_text.split()) if transcribed_text else 0,
            "studio_mastering_applied": bool(studio_mastering),
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ==============================================================================
# FASTAPI ROUTES
# ==============================================================================
def _run_async_worker(task_id: str, fn, req):
    try:
        import inspect
        sig = inspect.signature(fn)
        res = fn(req, task_id=task_id) if "task_id" in sig.parameters else fn(req)
        file_path = res.pop("_file_path", None) if isinstance(res, dict) else None
        with TASKS_LOCK:
            TASKS[task_id] = {"status": "completed", "result": res, "file_path": file_path}
    except Exception as e:
        with TASKS_LOCK:
            TASKS[task_id] = {"status": "failed", "error": str(e)}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@app.get("/")
@app.get("/health")
def health_check():
    if torch.cuda.is_available():
        f_mem, t_mem = torch.cuda.mem_get_info(0)
        gpu_str = f"{torch.cuda.get_device_name(0)} ({f_mem / 1024**3:.1f}GB / {t_mem / 1024**3:.1f}GB free)"
    else:
        gpu_str = "CPU"
    return {
        "status": "ready",
        "engine": "vieneu-v3-turbo",
        "server_version": SERVER_BUILD_VERSION,
        "model_id": LOADED_MODEL_REPO_ID,
        "gpu_info": gpu_str,
        "gpu_count": len(MODELS),
        "max_batch_size": OPT_BATCH_SIZE,
        "recommended_batch_size": OPT_BATCH_SIZE,
        "sampling_rate": VIENEU_SAMPLE_RATE,
        "default_voice": DEFAULT_PRESET_VOICE,
        "preset_voices": PRESET_VOICES_META,
    }

@app.get("/preset_voices")
def list_preset_voices_endpoint():
    return {
        "success": True,
        "model_id": LOADED_MODEL_REPO_ID,
        "default_voice": DEFAULT_PRESET_VOICE,
        "sampling_rate": VIENEU_SAMPLE_RATE,
        "voices": PRESET_VOICES_META,
    }

@app.post("/submit_generate")
def submit_generate(req: SynthesisRequest):
    tid = str(uuid.uuid4())
    with TASKS_LOCK:
        TASKS[tid] = {"status": "processing"}
    threading.Thread(target=_run_async_worker, args=(tid, _execute_generate, req), daemon=True).start()
    return {"success": True, "task_id": tid}

@app.post("/submit_srt_batch")
def submit_srt_batch(req: SrtBatchRequest):
    tid = str(uuid.uuid4())
    with TASKS_LOCK:
        TASKS[tid] = {"status": "processing"}
    threading.Thread(target=_run_async_worker, args=(tid, _execute_srt_batch, req), daemon=True).start()
    return {"success": True, "task_id": tid}

@app.post("/submit_studio_batch")
def submit_studio_batch(req: StudioBatchRequest):
    tid = str(uuid.uuid4())
    with TASKS_LOCK:
        TASKS[tid] = {"status": "processing"}
    threading.Thread(target=_run_async_worker, args=(tid, _execute_studio_batch, req), daemon=True).start()
    return {"success": True, "task_id": tid}

@app.post("/generate_studio_batch")
def generate_studio_batch_sync(req: StudioBatchRequest):
    try:
        return _execute_studio_batch(req)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@app.post("/generate")
def generate_audio(req: SynthesisRequest):
    try:
        return _execute_generate(req)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@app.post("/generate_srt_batch")
def generate_srt_batch(req: SrtBatchRequest):
    try:
        return _execute_srt_batch(req)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@app.post("/smart_prepare_voice")
def smart_prepare_voice(req: SmartPrepareVoiceRequest):
    try:
        raw_bytes = base64.b64decode(req.ref_audio_base64)
        return _smart_process_audio_and_align(
            raw_bytes=raw_bytes,
            ext=req.ref_audio_ext or "wav",
            user_text=req.ref_text or "",
            smart_trim=bool(req.smart_trim),
            smart_trim_head=bool(req.smart_trim_head),
            smart_trim_tail=bool(req.smart_trim_tail),
            auto_transcribe=bool(req.auto_transcribe),
            normalize_rms=bool(req.normalize_rms),
            studio_mastering=bool(req.studio_mastering),
        )
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/create_voice")
def create_voice(req: CreateVoiceRequest):
    import tempfile
    tmp_path = None
    try:
        raw_bytes = base64.b64decode(req.ref_audio_base64)
        ext = req.ref_audio_ext or "wav"
        final_text = req.ref_text.strip() if req.ref_text and req.ref_text.strip() else ""
        if req.smart_trim or req.studio_mastering or not final_text:
            prep = _smart_process_audio_and_align(
                raw_bytes=raw_bytes,
                ext=ext,
                user_text=final_text,
                smart_trim=bool(req.smart_trim),
                smart_trim_head=bool(req.smart_trim_head),
                smart_trim_tail=bool(req.smart_trim_tail),
                auto_transcribe=(not final_text),
                normalize_rms=bool(req.normalize_rms),
                studio_mastering=bool(req.studio_mastering),
            )
            if prep.get("success") and prep.get("clean_audio_base64"):
                raw_bytes = base64.b64decode(prep["clean_audio_base64"])
                ext = "wav"
                if not final_text and prep.get("ref_text"):
                    final_text = prep["ref_text"]

        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as f:
            f.write(raw_bytes)
            tmp_path = f.name

        try:
            wav_arr, _ = sf.read(tmp_path, dtype="float32")
            ref_rms = float(np.sqrt(np.mean(wav_arr**2))) if wav_arr.size else 0.08
        except Exception:
            ref_rms = 0.08

        with GPU_LOCKS[0], torch.inference_mode():
            speaker_emb, ref_codes = tts.encode_reference(tmp_path, denoise=bool(req.denoise))

        # Lưu tensor thuần giúp tương thích chéo hoàn toàn giữa NumPy Colab 2.x và Desktop Windows 1.x
        voice_profile = {
            "format": "vieneu_v3_voice",
            "engine": "vieneu-v3-turbo",
            "voice_name": req.voice_name or "voice",
            "speaker_emb": torch.from_numpy(np.asarray(speaker_emb, dtype=np.float32).copy()),
            "codes": torch.from_numpy(np.asarray(ref_codes, dtype=np.int64).copy()) if ref_codes is not None else None,
            "ref_text": final_text,
            "ref_rms": ref_rms,
            "sampling_rate": VIENEU_SAMPLE_RATE,
        }
        out_buf = io.BytesIO()
        torch.save(voice_profile, out_buf)
        prompt_b64 = base64.b64encode(out_buf.getvalue()).decode("utf-8")

        return {
            "success": True,
            "voice_name": req.voice_name,
            "prompt_base64": prompt_b64,
            "ref_text": final_text,
            "sampling_rate": VIENEU_SAMPLE_RATE,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

@app.get("/task_status/{task_id}")
def get_task_status(task_id: str):
    with TASKS_LOCK:
        task = TASKS.get(task_id)
    if not task:
        return {"status": "failed", "error": "Task not found"}
    if task["status"] == "completed":
        return {"status": "completed", "result": task["result"]}
    if task["status"] == "failed":
        return {"status": "failed", "error": task.get("error", "Unknown error")}
    return {"status": "processing"}

@app.get("/task_download/{task_id}")
def download_task_audio(task_id: str):
    with TASKS_LOCK:
        task = TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    fp = task.get("file_path")
    if not fp or not os.path.exists(fp):
        raise HTTPException(status_code=404, detail="Audio file not ready")
    ext = os.path.splitext(fp)[1].lstrip(".").lower()
    mtype = "audio/mpeg" if ext == "mp3" else ("audio/wav" if ext == "wav" else "audio/flac")
    return FileResponse(path=fp, media_type=mtype, filename=f"vieneu_{task_id}.{ext}")

@app.post("/task_clear/{task_id}")
def clear_task_status(task_id: str):
    with TASKS_LOCK:
        task = TASKS.pop(task_id, None)
    if task:
        fp = task.get("file_path")
        if fp and os.path.exists(fp):
            try:
                os.remove(fp)
            except Exception:
                pass
    return {"success": True}

@app.post("/purge_cache")
def purge_gpu_cache():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    return {"success": True, "message": "GPU VRAM and cache purged successfully."}


# ==============================================================================
# BƯỚC 4: CHẠY SERVER & CLOUDFLARE TUNNEL
# ==============================================================================
import urllib.request

def _find_available_port(start_port: int = 8000, max_tries: int = 50) -> int:
    for p in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

try:
    subprocess.run(["pkill", "-9", "-f", "cloudflared"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
except Exception:
    pass

API_PORT = _find_available_port(8000)
print(f"✅ Đã cấp phát cổng máy chủ nội bộ: {API_PORT}")

def run_api():
    nest_asyncio.apply()
    uvicorn.run(app, host="127.0.0.1", port=API_PORT, log_level="warning")

threading.Thread(target=run_api, daemon=True).start()

for _ in range(20):
    time.sleep(0.5)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{API_PORT}/health", timeout=2) as r:
            if r.status == 200:
                break
    except Exception:
        pass

def _start_cloudflare_tunnel(port: int):
    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        cf_bin = "/usr/local/bin/cloudflared"
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            cf_bin,
        )
        os.chmod(cf_bin, 0o755)
    url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    for attempt_idx, proto in enumerate(("http2", "http2", "auto"), start=1):
        try:
            subprocess.run(["pkill", "-9", "-f", "cloudflared"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        for _lf in ("cloudflare.log", "cloudflare_stderr.log"):
            if os.path.exists(_lf):
                try:
                    os.remove(_lf)
                except Exception:
                    pass
        print(f"Đang khởi tạo đường hầm Cloudflare (lần {attempt_idx}/3, protocol={proto})...")
        err_file = open("cloudflare_stderr.log", "w", encoding="utf-8", errors="ignore")
        proc = subprocess.Popen(
            [cf_bin, "tunnel", "--no-autoupdate", "--protocol", proto, "--url", f"http://127.0.0.1:{port}", "--logfile", "cloudflare.log"],
            stdout=subprocess.DEVNULL,
            stderr=err_file,
        )
        found_url = None
        for _ in range(90):
            time.sleep(0.5)
            for _lf in ("cloudflare.log", "cloudflare_stderr.log"):
                if os.path.exists(_lf):
                    try:
                        with open(_lf, "r", encoding="utf-8", errors="ignore") as f:
                            matches = url_pattern.findall(f.read())
                            if matches:
                                found_url = matches[0]
                                break
                    except Exception:
                        pass
            if found_url or proc.poll() is not None:
                break
        try:
            err_file.close()
        except Exception:
            pass
        if found_url:
            return proc, found_url
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        if attempt_idx < 3:
            time.sleep(3)
    return None, None

def _wait_for_tunnel_ready(url: str, max_wait_s: float = 15.0) -> bool:
    import json as _json
    import urllib.parse as _up
    host = _up.urlparse(url).hostname
    deadline = time.time() + max_wait_s
    time.sleep(2.0)
    while time.time() < deadline:
        dns_ready = False
        if host:
            try:
                req = urllib.request.Request(f"https://dns.google/resolve?name={host}&type=A", headers={"Accept": "application/dns-json"})
                with urllib.request.urlopen(req, timeout=3) as dr:
                    if dr.status == 200:
                        payload = _json.loads(dr.read().decode("utf-8", errors="ignore"))
                        dns_ready = any(a.get("type") == 1 for a in (payload.get("Answer") or []))
            except Exception:
                dns_ready = False
        if dns_ready:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=4) as hr:
                    if hr.status == 200:
                        return True
            except Exception:
                pass
        time.sleep(1.5)
    return False

tunnel_proc, public_url = _start_cloudflare_tunnel(API_PORT)
if public_url:
    print("⏳ Đang kiểm tra đồng bộ DNS & đường hầm Cloudflare Edge...")
    _wait_for_tunnel_ready(public_url, max_wait_s=15.0)
    print("\n" + "=" * 68)
    print(f"🚀 ĐÃ KẾT NỐI VIENEU-TTS V3 TURBO COLAB THÀNH CÔNG! ({LOADED_MODEL_REPO_ID} | batch={OPT_BATCH_SIZE})")
    print(f"👉 DÁN LINK NÀY VÀO TOOL DESKTOP: {public_url}")
    print("=" * 68 + "\n")
    print("⏳ Server đang chạy ngầm... Giữ tab Colab mở để sử dụng GPU.")
    try:
        tunnel_proc.wait()
    except KeyboardInterrupt:
        print("Đã dừng server.")
else:
    print("❌ Lỗi: Không thể lấy link Cloudflare sau 3 lần thử. Hãy thử 'Thời gian chạy -> Ngắt kết nối và xóa thời gian chạy' để đổi máy ảo Colab mới.")
