"""
Voice Creation & Processing Workers for VieNeu-TTS v3 Turbo (48kHz).
"""
import os
import json
import time
import logging
import tempfile
import numpy as np
import soundfile as sf
from PySide6.QtCore import QThread, Signal

from vieneu_studio.models.config import VieNeuGenerationConfig
from vieneu_studio.utils.colab_client import DEFAULT_SAMPLE_RATE
from vieneu_studio.utils.voice_utils import (
    morph_audio,
    blend_prompts,
    sanitize_instruct_input,
    is_preset_voice,
    make_preset_prompt_ref,
    is_legacy_omnivoice_prompt,
)


class VoiceCreateWorker(QThread):
    finished = Signal(str, str)
    progress = Signal(int, str, str)

    def __init__(self, ref_audio, ref_text, voice_name, colab_client, smart_trim=True, smart_trim_head=True, smart_trim_tail=True, normalize_rms=True, studio_mastering=False, denoise=False, emotion_meta=None):
        super().__init__()
        self.ref_audio = ref_audio
        self.ref_text = ref_text
        self.voice_name = voice_name
        self.colab_client = colab_client
        self.smart_trim = smart_trim
        self.smart_trim_head = smart_trim_head
        self.smart_trim_tail = smart_trim_tail
        self.normalize_rms = normalize_rms
        self.studio_mastering = studio_mastering
        self.denoise = bool(denoise)
        self.emotion_meta = emotion_meta or {}

    def run(self):
        try:
            voices_dir = os.path.join("user_data", "vieneu", "voices")
            os.makedirs(voices_dir, exist_ok=True)
            voice_path = os.path.join(voices_dir, f"{self.voice_name}.pt")
            meta_path = os.path.join(voices_dir, f"{self.voice_name}.json")

            self.progress.emit(25, "Uploading", "Đang gửi audio mẫu lên VieNeu Colab GPU...")
            self.progress.emit(55, "Extracting", "VieNeu đang mã hóa Speaker Embedding & MOSS 48kHz tokens...")
            name, prompt = self.colab_client.create_voice(
                ref_audio_path=self.ref_audio,
                ref_text=self.ref_text,
                voice_name=self.voice_name,
                smart_trim=self.smart_trim,
                smart_trim_head=self.smart_trim_head,
                smart_trim_tail=self.smart_trim_tail,
                normalize_rms=self.normalize_rms,
                studio_mastering=self.studio_mastering,
                denoise=self.denoise,
            )
            import torch
            torch.save(prompt, voice_path)

            meta_data = {
                "voice_name": self.voice_name,
                "engine": "vieneu-v3-turbo",
                "sampling_rate": DEFAULT_SAMPLE_RATE,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": bool(self.studio_mastering),
                "emotion_style_id": self.emotion_meta.get("style_id", "storytelling"),
                "emotion_name": self.emotion_meta.get("style_name", "Tự nhiên & Truyền cảm"),
                "instruct": self.emotion_meta.get("instruct", ""),
            }
            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)
            except Exception as j_err:
                logging.warning(f"Failed to write sidecar voice metadata: {j_err}")

            self.progress.emit(100, "Done", f"Đã lưu giọng VieNeu: {self.voice_name}")
            self.finished.emit(self.voice_name, "")
        except Exception as e:
            logging.exception("Failed to create voice")
            self.finished.emit("", str(e))


class VoicePrepareWorker(QThread):
    finished = Signal(dict, str)
    progress = Signal(int, str, str)

    def __init__(self, ref_audio_path, ref_text, auto_transcribe, smart_trim=True, smart_trim_head=True, smart_trim_tail=True, normalize_rms=True, studio_mastering=True, colab_client=None, denoise=False):
        super().__init__()
        self.ref_audio_path = ref_audio_path
        self.ref_text = ref_text
        self.auto_transcribe = auto_transcribe
        self.smart_trim = smart_trim
        self.smart_trim_head = smart_trim_head
        self.smart_trim_tail = smart_trim_tail
        self.normalize_rms = normalize_rms
        self.studio_mastering = studio_mastering
        self.colab_client = colab_client
        self.denoise = bool(denoise)

    def run(self):
        try:
            self.progress.emit(20, "Tải âm thanh", "Đang gửi file âm thanh mẫu lên Colab GPU...")
            self.progress.emit(50, "AI Xử lý", "Whisper AI nhận diện lời thoại & AI Studio Mastering...")
            res = self.colab_client.smart_prepare_voice(
                ref_audio_path=self.ref_audio_path,
                ref_text=self.ref_text,
                auto_transcribe=self.auto_transcribe,
                smart_trim=self.smart_trim,
                smart_trim_head=self.smart_trim_head,
                smart_trim_tail=self.smart_trim_tail,
                normalize_rms=self.normalize_rms,
                studio_mastering=self.studio_mastering,
            )
            self.progress.emit(100, "Hoàn tất", "Đã chuẩn hóa âm thanh 3-8s & khớp lời thoại thành công!")
            self.finished.emit(res, "")
        except Exception as e:
            logging.exception("Failed to prepare voice audio")
            self.finished.emit({}, str(e))


class CrossLingualVoiceWorker(QThread):
    finished = Signal(str, str)
    preview_finished = Signal(np.ndarray, int, str)
    progress = Signal(int, str, str)

    def __init__(
        self,
        source_type: str,
        source_voice_name: str,
        source_audio_path: str,
        target_lang: str,
        accent_instruct: str,
        calib_text: str,
        guidance_scale: float,
        denoise: bool,
        preprocess: bool,
        new_voice_name: str,
        action: str,
        colab_client=None,
        cached_waveform=None,
        cached_sr=DEFAULT_SAMPLE_RATE,
        num_step: int = 32,
    ):
        super().__init__()
        self.source_type = source_type
        self.source_voice_name = source_voice_name
        self.source_audio_path = source_audio_path
        self.target_lang = target_lang
        self.accent_instruct = accent_instruct
        self.calib_text = calib_text
        self.guidance_scale = guidance_scale
        self.denoise = denoise
        self.preprocess = preprocess
        self.new_voice_name = new_voice_name
        self.action = action
        self.colab_client = colab_client
        self.cached_waveform = cached_waveform
        self.cached_sr = cached_sr
        self.num_step = int(num_step) if num_step else 32
        self._is_running = True

    def stop(self):
        self._is_running = False

    def run(self):
        import torch
        tmp_wav = None
        try:
            voices_dir = os.path.join("user_data", "vieneu", "voices")
            os.makedirs(voices_dir, exist_ok=True)

            source_prompt = None
            if self.source_type == "system":
                if is_preset_voice(self.source_voice_name):
                    self.progress.emit(15, "Đọc Giọng Gốc", f"Đang nạp Preset '{self.source_voice_name}'...")
                    source_prompt = make_preset_prompt_ref(self.source_voice_name)
                else:
                    src_path = os.path.join(voices_dir, f"{self.source_voice_name}.pt")
                    if not os.path.exists(src_path):
                        raise FileNotFoundError(f"Không tìm thấy voice gốc: {self.source_voice_name}.pt")
                    self.progress.emit(15, "Đọc Giọng Gốc", f"Đang nạp profile '{self.source_voice_name}'...")
                    source_prompt = torch.load(src_path, map_location="cpu", weights_only=False)
                    if is_legacy_omnivoice_prompt(source_prompt):
                        raise ValueError("Voice gốc thuộc định dạng OmniVoice cũ. Hãy chọn giọng [Preset] VieNeu hoặc tạo lại từ file .wav!")
            else:
                if not os.path.exists(self.source_audio_path):
                    raise FileNotFoundError(f"Không tìm thấy file audio: {self.source_audio_path}")
                self.progress.emit(15, "Trích Xuất Audio", "Đang trích xuất speaker embedding VieNeu từ audio mẫu...")
                _, source_prompt = self.colab_client.create_voice(
                    ref_audio_path=self.source_audio_path, ref_text="", voice_name="temp_source"
                )

            if not self._is_running:
                return

            waveform = self.cached_waveform
            sr = self.cached_sr

            if waveform is None or len(waveform) == 0:
                self.progress.emit(35, "Cross-lingual AI", f"VieNeu đang đọc hiệu chuẩn sang {self.target_lang.upper()}...")
                gen_config = VieNeuGenerationConfig(temperature=0.78, top_p=0.95, top_k=25, repetition_penalty=1.20, denoise=self.denoise)
                kwargs = {
                    "voice_clone_prompt": source_prompt,
                    "generation_config": gen_config,
                    "language": self.target_lang if self.target_lang != "Auto" else None,
                    "speed": 1.0,
                }
                if self.accent_instruct and self.accent_instruct.strip():
                    kwargs["instruct"] = self.accent_instruct.strip()

                audio_np, sampling_rate = self.colab_client.generate(self.calib_text, **kwargs)
                if sampling_rate:
                    sr = sampling_rate
                if len(audio_np.shape) > 1:
                    audio_np = audio_np.squeeze()
                waveform = audio_np if audio_np.dtype == np.int16 else np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)

            if not self._is_running:
                return

            if self.action == "preview":
                self.progress.emit(100, "Hoàn Thành", "Đã tạo mẫu thành công! Bấm 'Nghe Thử'.")
                self.preview_finished.emit(waveform, sr, "")
                return

            self.progress.emit(70, "Chuẩn Bị Profile", "Đang xuất audio hiệu chuẩn 48kHz...")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = tf.name
            sf.write(tmp_wav, waveform, sr)

            self.progress.emit(85, "Trích Xuất Vector", f"Colab GPU đang đóng gói profile VieNeu '{self.new_voice_name}'...")
            _, new_prompt = self.colab_client.create_voice(
                ref_audio_path=tmp_wav, ref_text=self.calib_text, voice_name=self.new_voice_name,
                smart_trim=False, normalize_rms=True, studio_mastering=False,
            )
            torch.save(new_prompt, os.path.join(voices_dir, f"{self.new_voice_name}.pt"))

            meta_path = os.path.join(voices_dir, f"{self.new_voice_name}.json")
            meta_data = {
                "voice_name": self.new_voice_name,
                "engine": "vieneu-v3-turbo",
                "sampling_rate": int(sr or DEFAULT_SAMPLE_RATE),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": False,
                "target_language": self.target_lang,
                "emotion_style_id": "cross_lingual",
                "emotion_name": f"Cross-lingual ({self.target_lang.upper()})",
                "accent_used": sanitize_instruct_input(self.accent_instruct) if self.accent_instruct else "",
                "instruct": "",
            }
            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)
            except Exception as j_err:
                logging.warning(f"Failed to write sidecar cross-lingual metadata: {j_err}")

            self.progress.emit(100, "Thành Công", f"Đã lưu profile VieNeu '{self.new_voice_name}'!")
            self.finished.emit(self.new_voice_name, "")
        except Exception as e:
            logging.exception("CrossLingualVoiceWorker error")
            if self.action == "preview":
                self.preview_finished.emit(np.array([]), DEFAULT_SAMPLE_RATE, str(e))
            else:
                self.finished.emit("", str(e))
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass


class MixVoiceWorker(QThread):
    finished = Signal(str, str)
    preview_finished = Signal(np.ndarray, int, str)
    progress = Signal(int, str, str)

    def __init__(
        self,
        mode: str,
        source_voice_name: str,
        voice_a_name: str,
        voice_b_name: str,
        blend_ratio: float,
        pitch_steps: float,
        formant_ratio: float,
        instruct: str,
        speed: float,
        calib_text: str,
        guidance_scale: float,
        denoise: bool,
        preprocess: bool,
        new_voice_name: str,
        action: str,
        colab_client=None,
        cached_waveform=None,
        cached_sr=DEFAULT_SAMPLE_RATE,
        num_step: int = 32,
        target_lang: str = "auto",
    ):
        super().__init__()
        self.mode = mode
        self.source_voice_name = source_voice_name
        self.voice_a_name = voice_a_name
        self.voice_b_name = voice_b_name
        self.blend_ratio = blend_ratio
        self.pitch_steps = pitch_steps
        self.formant_ratio = formant_ratio
        self.instruct = instruct
        self.speed = speed
        self.calib_text = calib_text
        self.guidance_scale = guidance_scale
        self.denoise = denoise
        self.preprocess = preprocess
        self.new_voice_name = new_voice_name
        self.action = action
        self.colab_client = colab_client
        self.cached_waveform = cached_waveform
        self.cached_sr = cached_sr
        self.num_step = int(num_step) if num_step else 32
        self.target_lang = target_lang
        self._is_running = True

    def stop(self):
        self._is_running = False

    def _load_source_prompt(self, voices_dir: str, voice_label: str):
        import torch
        if is_preset_voice(voice_label):
            return make_preset_prompt_ref(voice_label)
        p_path = os.path.join(voices_dir, f"{voice_label}.pt")
        if not os.path.exists(p_path):
            raise FileNotFoundError(f"Không tìm thấy voice gốc: {voice_label}.pt")
        obj = torch.load(p_path, map_location="cpu", weights_only=False)
        if is_legacy_omnivoice_prompt(obj):
            raise ValueError(f"Voice '{voice_label}' thuộc định dạng OmniVoice cũ. Hãy chọn giọng [Preset] hoặc tạo lại từ file .wav!")
        return obj

    def run(self):
        import torch
        tmp_wav = None
        try:
            voices_dir = os.path.join("user_data", "vieneu", "voices")
            os.makedirs(voices_dir, exist_ok=True)
            target_prompt = None

            if self.mode == "morph":
                self.progress.emit(10, "Nạp Giọng", f"Đang nạp giọng gốc '{self.source_voice_name}'...")
                target_prompt = self._load_source_prompt(voices_dir, self.source_voice_name)
            elif self.mode == "blend":
                if is_preset_voice(self.voice_a_name) or is_preset_voice(self.voice_b_name):
                    raise ValueError(
                        "Chức năng Lai trộn vector A+B yêu cầu 2 file giọng .pt đã lưu trong Thư viện.\n"
                        "Mẹo: Với giọng [Preset], bạn hãy dùng tab Biến đổi Cao độ/Vòm họng rồi lưu thành .pt trước!"
                    )
                self.progress.emit(10, "Nạp Giọng", f"Đang nạp Giọng A ({self.voice_a_name}) & Giọng B ({self.voice_b_name})...")
                prompt_a = self._load_source_prompt(voices_dir, self.voice_a_name)
                prompt_b = self._load_source_prompt(voices_dir, self.voice_b_name)
                self.progress.emit(25, "Hòa Trộn Vector", f"Đang lai trộn speaker embedding ({int(self.blend_ratio*100)}% A - {int((1-self.blend_ratio)*100)}% B)...")
                target_prompt = blend_prompts(prompt_a, prompt_b, ratio_a=self.blend_ratio)

            if not self._is_running:
                return

            waveform = self.cached_waveform
            sr = self.cached_sr

            if waveform is None or len(waveform) == 0:
                self.progress.emit(40, "Sinh Âm Thanh", "Colab GPU đang đọc câu hiệu chuẩn 48kHz...")
                gen_config = VieNeuGenerationConfig(temperature=0.80, top_p=0.95, top_k=25, repetition_penalty=1.20, denoise=self.denoise)
                kwargs = {
                    "voice_clone_prompt": target_prompt,
                    "generation_config": gen_config,
                    "speed": self.speed,
                }
                if self.target_lang and self.target_lang != "auto":
                    kwargs["language"] = self.target_lang
                if self.instruct and self.instruct.strip():
                    kwargs["instruct"] = sanitize_instruct_input(self.instruct)

                audio_np, sampling_rate = self.colab_client.generate(self.calib_text, **kwargs)
                if sampling_rate:
                    sr = sampling_rate
                if len(audio_np.shape) > 1:
                    audio_np = audio_np.squeeze()

                if abs(self.pitch_steps) > 0.05 or abs(self.formant_ratio - 1.0) > 0.01:
                    self.progress.emit(65, "Biến Đổi DSP", f"Đang dịch Pitch ({self.pitch_steps:+.1f} st) & Formant ({self.formant_ratio:.2f}x)...")
                    audio_np = morph_audio(audio_np, sr, pitch_steps=self.pitch_steps, formant_ratio=self.formant_ratio)

                waveform = audio_np if audio_np.dtype == np.int16 else np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)

            if not self._is_running:
                return

            if self.action == "preview":
                self.progress.emit(100, "Hoàn Thành", "Đã tạo mẫu thành công! Bấm 'Nghe Thử Mẫu' để kiểm tra.")
                self.preview_finished.emit(waveform, sr, "")
                return

            self.progress.emit(75, "Xuất Audio Chuẩn", "Đang ghi file audio 48kHz ra vùng đệm...")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = tf.name
            sf.write(tmp_wav, waveform, sr)

            self.progress.emit(85, "Trích Xuất Vector", f"Colab GPU đang mã hóa profile VieNeu '{self.new_voice_name}'...")
            _, new_prompt = self.colab_client.create_voice(
                ref_audio_path=tmp_wav, ref_text=self.calib_text, voice_name=self.new_voice_name,
                smart_trim=False, normalize_rms=True, studio_mastering=False,
            )
            torch.save(new_prompt, os.path.join(voices_dir, f"{self.new_voice_name}.pt"))

            meta_path = os.path.join(voices_dir, f"{self.new_voice_name}.json")
            meta_data = {
                "voice_name": self.new_voice_name,
                "engine": "vieneu-v3-turbo",
                "sampling_rate": int(sr or DEFAULT_SAMPLE_RATE),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "studio_mastering": False,
                "emotion_style_id": "mix_voice",
                "emotion_name": "Mix Voice (Voice Morphing & Fusion)",
                "mode": self.mode,
                "applied_instruct": sanitize_instruct_input(self.instruct) if self.instruct else "",
                "instruct": "",
            }
            if self.mode == "morph":
                meta_data["source_voice"] = self.source_voice_name
                meta_data["pitch_steps"] = self.pitch_steps
                meta_data["formant_ratio"] = self.formant_ratio
            else:
                meta_data["voice_a"] = self.voice_a_name
                meta_data["voice_b"] = self.voice_b_name
                meta_data["blend_ratio_a"] = self.blend_ratio

            try:
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)
            except Exception as j_err:
                logging.warning(f"Failed to write sidecar mix voice metadata: {j_err}")

            self.progress.emit(100, "Thành Công", f"Đã lưu thành công profile VieNeu '{self.new_voice_name}'!")
            self.finished.emit(self.new_voice_name, "")

        except Exception as e:
            logging.exception("MixVoiceWorker error")
            if self.action == "preview":
                self.preview_finished.emit(np.array([], dtype=np.int16), DEFAULT_SAMPLE_RATE, str(e))
            else:
                self.finished.emit("", str(e))
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass
