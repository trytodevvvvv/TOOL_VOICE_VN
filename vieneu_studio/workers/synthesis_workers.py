"""
Audio Synthesis Workers (Single/Long text and SRT subtitle batch) for VieNeu-TTS v3 Turbo (48kHz).
"""
import os
import re
import logging
import numpy as np
import soundfile as sf
from PySide6.QtCore import QThread, Signal

from vieneu_studio.utils.text import _split_into_sentences
from vieneu_studio.utils.voice_utils import (
    sanitize_instruct_input,
    is_preset_voice,
    make_preset_prompt_ref,
    parse_preset_voice_id,
    is_legacy_omnivoice_prompt,
)
from vieneu_studio.utils.colab_client import get_colab_batch_size, DEFAULT_SAMPLE_RATE


def _resolve_synthesis_prompt(voice_path: str, voice_name: str):
    """Giải mã voice_clone_prompt cho Preset VieNeu hoặc file .pt VieNeu."""
    for cand in (voice_path, voice_name):
        if cand and is_preset_voice(cand):
            return make_preset_prompt_ref(cand)

    if voice_path and os.path.exists(voice_path):
        import torch
        from vieneu_studio.models.config import VoiceClonePrompt  # noqa: F401
        prompt = torch.load(voice_path, map_location="cpu", weights_only=False)
        if is_legacy_omnivoice_prompt(prompt):
            raise ValueError(
                f"File giọng '{os.path.basename(voice_path)}' thuộc định dạng OmniVoice cũ (không tương thích VieNeu-TTS 48kHz).\n"
                "Hãy chọn một giọng [Preset] VieNeu hoặc bấm 'Tạo Giọng Mới' từ file .wav/.mp3 mẫu (3-8 giây)!"
            )
        return prompt
    return None


class SynthesisWorker(QThread):
    finished = Signal(np.ndarray, int, str)
    progress = Signal(int, str, str)
    segment_done = Signal(int, str)

    def __init__(
        self,
        text,
        kwargs,
        colab_client,
        voice_path=None,
        split_files: bool = False,
        merge_master: bool = True,
        output_dir: str = "",
        naming_format: str = "name_turn",
        voice_name: str = "",
        pause_duration: float = 0.40,
        split_mode: str = "sentence",
    ):
        super().__init__()
        self.text = text
        self.kwargs = kwargs
        self.colab_client = colab_client
        self.voice_path = voice_path
        self.split_files = bool(split_files)
        self.merge_master = bool(merge_master)
        self.output_dir = output_dir
        self.naming_format = naming_format
        self.voice_name = voice_name
        self.pause_duration = float(pause_duration)
        self.split_mode = split_mode if split_mode in ("sentence", "line") else "sentence"
        self.generated_files = []
        self.qa_warnings = []
        self._is_running = True

    def stop(self):
        self._is_running = False

    @staticmethod
    def parse_text_segments(text: str, split_mode: str = "sentence") -> list:
        raw_lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if line.strip()]
        if not raw_lines:
            return []

        cleaned_lines = []
        for line in raw_lines:
            m = re.match(r'^(?:\[\s*#?\d+\s*\]|#\d+\s*[:\-]?|\d+\s*[:\-])\s*(.*)$', line)
            content = m.group(1).strip() if m and m.group(1).strip() else line
            if content:
                cleaned_lines.append(content)

        if not cleaned_lines:
            return []
        if split_mode == "line" and len(cleaned_lines) > 1:
            return cleaned_lines

        all_sentences = []
        for ln in cleaned_lines:
            sents = _split_into_sentences(ln)
            all_sentences.extend(sents if sents else [ln])
        return all_sentences

    def run(self):
        try:
            if "voice_clone_prompt" not in self.kwargs or self.kwargs.get("voice_clone_prompt") is None:
                self.progress.emit(5, "Loading Voice", "Đang nạp giọng VieNeu...")
                resolved_p = _resolve_synthesis_prompt(self.voice_path or "", self.voice_name or "")
                if resolved_p is not None:
                    self.kwargs["voice_clone_prompt"] = resolved_p
                    if isinstance(resolved_p, str) and resolved_p.startswith("preset:"):
                        self.kwargs["preset_voice"] = resolved_p[len("preset:"):]

            if not self.split_files:
                self.progress.emit(15, "Connecting", "Đang gửi yêu cầu lên GPU VieNeu Colab...")
                self.progress.emit(35, "Synthesizing", "GPU đang sinh âm thanh 48kHz...")

                def dl_cb(pct, msg):
                    self.progress.emit(45 + int(pct * 0.5), "Downloading", msg)

                waveform, sr = self.colab_client.generate(self.text, progress_callback=dl_cb, **self.kwargs)
                self.progress.emit(98, "Finalizing", "Hoàn tất giải mã âm thanh 48kHz...")
                self.finished.emit(waveform, sr, "")
                return

            segments = self.parse_text_segments(self.text, split_mode=self.split_mode)
            if not segments:
                raise ValueError("Không tìm thấy nội dung văn bản hợp lệ để tách file.")

            if self.output_dir:
                os.makedirs(self.output_dir, exist_ok=True)

            if is_preset_voice(self.voice_name or self.voice_path or ""):
                raw_vname = parse_preset_voice_id(self.voice_name or self.voice_path or "preset")
            else:
                raw_vname = self.voice_name.strip() or (
                    os.path.splitext(os.path.basename(self.voice_path))[0] if self.voice_path else "voice"
                )
            clean_name = re.sub(r'[^\w\-_\.]', '_', raw_vname.strip()) or "voice"

            prompt_obj = self.kwargs.get("voice_clone_prompt")
            voices_prompts = {"clone_voice": prompt_obj} if prompt_obj is not None else {}
            speed_val = float(self.kwargs.get("speed", 1.0))
            base_inst = self.kwargs.get("instruct")
            resolved_inst = sanitize_instruct_input(base_inst) if base_inst else None

            total_segments = len(segments)
            batch_size = (
                self.colab_client.get_effective_batch_size()
                if hasattr(self.colab_client, "get_effective_batch_size")
                else get_colab_batch_size()
            )
            sampling_rate = DEFAULT_SAMPLE_RATE
            audio_pieces = []

            for b_start in range(0, total_segments, batch_size):
                if not self._is_running:
                    self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                    return

                b_end = min(b_start + batch_size, total_segments)
                batch_segs = segments[b_start:b_end]
                pct = int(10 + (b_start / total_segments) * 82)
                first_prev = batch_segs[0][:28] + ("..." if len(batch_segs[0]) > 28 else "")
                self.progress.emit(
                    pct,
                    "Synthesizing",
                    f'[Colab GPU · Batch {len(batch_segs)}] Câu {b_start + 1}..{b_end}/{total_segments}: "{first_prev}"'
                )

                if hasattr(self.colab_client, "generate_studio_batch") and prompt_obj is not None:
                    pv = prompt_obj[len("preset:"):] if isinstance(prompt_obj, str) and prompt_obj.startswith("preset:") else ""
                    batch_items = [
                        {
                            "text": seg_text,
                            "voice_key": "clone_voice",
                            "preset_voice": pv,
                            "speed": speed_val,
                            "instruct": resolved_inst,
                        }
                        for seg_text in batch_segs
                    ]
                    batch_outputs = self.colab_client.generate_studio_batch(batch_items, voices_prompts, **self.kwargs)
                    batch_qa_warns = getattr(self.colab_client, "last_batch_qa_warnings", []) or []
                    for w_item in batch_qa_warns:
                        self.qa_warnings.append({
                            "seq": b_start + int(w_item.get("index", 0)) + 1,
                            "score": float(w_item.get("score", 0.0)),
                            "reasons": list(w_item.get("reasons", []) or []),
                        })
                else:
                    batch_outputs = []
                    for seg_text in batch_segs:
                        a_np, s_r = self.colab_client.generate(seg_text, **self.kwargs)
                        if a_np.dtype == np.int16:
                            a_np = a_np.astype(np.float32) / 32768.0
                        batch_outputs.append((a_np, s_r))

                for offset, (audio_np, sr) in enumerate(batch_outputs):
                    if not self._is_running:
                        self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                        return

                    idx = b_start + offset
                    global_seq = idx + 1
                    if sr:
                        sampling_rate = sr
                    if len(audio_np.shape) > 1:
                        audio_np = audio_np.squeeze()
                    if audio_np.dtype == np.int16:
                        audio_float = audio_np.astype(np.float32) / 32768.0
                        audio_save = audio_np
                    else:
                        audio_float = audio_np.astype(np.float32)
                        audio_save = np.clip(audio_float * 32767, -32768, 32767).astype(np.int16)

                    if self.output_dir:
                        filename = f"{global_seq:03d}_{clean_name}_{global_seq}.wav" if self.naming_format == "seq_name_turn" else f"{clean_name}_{global_seq}.wav"
                        file_path = os.path.join(self.output_dir, filename)
                        sf.write(file_path, audio_save, sampling_rate)
                        self.generated_files.append(file_path)
                        self.segment_done.emit(global_seq, file_path)

                    if self.merge_master:
                        audio_pieces.append(audio_float)
                        if idx < total_segments - 1 and self.pause_duration > 0:
                            silence_samples = int(self.pause_duration * sampling_rate)
                            if silence_samples > 0:
                                audio_pieces.append(np.zeros(silence_samples, dtype=np.float32))

            if self.merge_master and audio_pieces:
                self.progress.emit(95, "Stitching Audio", "Đang ghép nối toàn bộ các câu thành file Master...")
                waveform = np.clip(np.concatenate(audio_pieces) * 32767, -32768, 32767).astype(np.int16)
            else:
                waveform = np.array([], dtype=np.int16)

            self.progress.emit(98, "Finalizing", "Hoàn tất xuất âm thanh 48kHz...")
            self.finished.emit(waveform, sampling_rate, "")
        except Exception as e:
            logging.exception("Synthesis error")
            self.finished.emit(np.array([], dtype=np.int16), 0, str(e))


class SrtSynthesisWorker(QThread):
    finished = Signal(np.ndarray, int, str)
    progress = Signal(int, str, str)
    segment_done = Signal(int, str)

    def __init__(
        self,
        srt_text,
        voice_clone_prompt,
        kwargs,
        colab_client,
        voice_path=None,
        split_files: bool = False,
        merge_master: bool = True,
        output_dir: str = "",
        naming_format: str = "name_turn",
        voice_name: str = "",
    ):
        super().__init__()
        self.srt_text = srt_text
        self.voice_clone_prompt = voice_clone_prompt
        self.kwargs = kwargs
        self.colab_client = colab_client
        self.voice_path = voice_path
        self.split_files = bool(split_files)
        self.merge_master = bool(merge_master)
        self.output_dir = output_dir
        self.naming_format = naming_format
        self.voice_name = voice_name
        self.generated_files = []
        self._is_running = True

    def run(self):
        try:
            if not self.voice_clone_prompt:
                self.progress.emit(3, "Loading Voice", "Đang nạp giọng VieNeu...")
                self.voice_clone_prompt = _resolve_synthesis_prompt(self.voice_path or "", self.voice_name or "")
            self.progress.emit(5, "Parsing SRT", "Đang phân tích các đoạn phụ đề SRT...")
            blocks = self.parse_srt(self.srt_text)
            if not blocks:
                raise ValueError("Không tìm thấy block phụ đề hợp lệ trong nội dung SRT.")

            if self.split_files and self.output_dir:
                os.makedirs(self.output_dir, exist_ok=True)

            if is_preset_voice(self.voice_name or self.voice_path or ""):
                raw_vname = parse_preset_voice_id(self.voice_name or self.voice_path or "srt_voice")
            else:
                raw_vname = self.voice_name.strip() or (
                    os.path.splitext(os.path.basename(self.voice_path))[0] if self.voice_path else "srt_voice"
                )
            clean_name = re.sub(r'[^\w\-_\.]', '_', raw_vname.strip()) or "srt_voice"

            sampling_rate = DEFAULT_SAMPLE_RATE
            total_duration = blocks[-1]['end']
            final_audio = np.zeros(int(total_duration * sampling_rate), dtype=np.float32) if self.merge_master else None

            total_blocks = len(blocks)
            batch_size = (
                self.colab_client.get_effective_batch_size()
                if hasattr(self.colab_client, "get_effective_batch_size")
                else get_colab_batch_size()
            )
            total_batches = (total_blocks + batch_size - 1) // batch_size

            for batch_idx in range(total_batches):
                if not self._is_running:
                    self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                    return

                start_i = batch_idx * batch_size
                end_i = min(start_i + batch_size, total_blocks)
                batch_blocks = blocks[start_i:end_i]

                pct = int((batch_idx / total_batches) * 85) + 10
                self.progress.emit(pct, "Synthesizing", f"[Colab GPU] Đang tạo câu phụ đề {start_i+1}-{end_i}/{total_blocks}...")

                block_kwargs = self.kwargs.copy()
                block_kwargs['duration'] = [b['end'] - b['start'] for b in batch_blocks]
                block_kwargs['voice_clone_prompt'] = self.voice_clone_prompt
                if isinstance(self.voice_clone_prompt, str) and self.voice_clone_prompt.startswith("preset:"):
                    block_kwargs['preset_voice'] = self.voice_clone_prompt[len("preset:"):]

                audio_tuples = self.colab_client.generate_srt_batch(batch_blocks, **block_kwargs)
                audio_list = [t[0] for t in audio_tuples]
                if audio_tuples and audio_tuples[0][1]:
                    returned_sr = int(audio_tuples[0][1])
                    if returned_sr != sampling_rate and batch_idx == 0 and self.merge_master:
                        sampling_rate = returned_sr
                        final_audio = np.zeros(int(total_duration * sampling_rate), dtype=np.float32)
                    else:
                        sampling_rate = returned_sr

                for idx, block in enumerate(batch_blocks):
                    if idx < len(audio_list):
                        global_seq = start_i + idx + 1
                        block_audio = audio_list[idx]
                        if len(block_audio.shape) > 1:
                            block_audio = block_audio.squeeze()
                        if block_audio.dtype == np.int16:
                            block_float = block_audio.astype(np.float32) / 32768.0
                            block_save = block_audio
                        else:
                            block_float = block_audio.astype(np.float32)
                            block_save = np.clip(block_float * 32767, -32768, 32767).astype(np.int16)

                        if self.split_files and self.output_dir and len(block_save) > 0:
                            filename = f"{global_seq:03d}_{clean_name}_{global_seq}.wav" if self.naming_format == "seq_name_turn" else f"{clean_name}_{global_seq}.wav"
                            file_path = os.path.join(self.output_dir, filename)
                            sf.write(file_path, block_save, sampling_rate)
                            self.generated_files.append(file_path)
                            self.segment_done.emit(global_seq, file_path)

                        if self.merge_master and final_audio is not None:
                            start_idx = int(block['start'] * sampling_rate)
                            end_idx = start_idx + len(block_float)
                            if end_idx > len(final_audio):
                                final_audio = np.concatenate([final_audio, np.zeros(end_idx - len(final_audio), dtype=np.float32)])
                            final_audio[start_idx:end_idx] += block_float

            self.progress.emit(95, "Postprocessing", "Đang xuất âm thanh SRT hoàn chỉnh...")
            waveform = np.clip(final_audio * 32767, -32768, 32767).astype(np.int16) if (self.merge_master and final_audio is not None) else np.array([], dtype=np.int16)
            self.finished.emit(waveform, sampling_rate, "")

        except Exception as e:
            logging.exception("SRT synthesis error")
            self.finished.emit(np.array([], dtype=np.int16), 0, str(e))

    def stop(self):
        self._is_running = False

    def parse_srt(self, srt_text):
        blocks = []
        srt_text = srt_text.replace('\r\n', '\n').replace('\r', '\n')
        for raw_block in srt_text.strip().split('\n\n'):
            lines = [line.strip() for line in raw_block.split('\n') if line.strip()]
            if len(lines) >= 3:
                match = re.match(r"(\d+):(\d+):(\d+)[,\.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,\.](\d+)", lines[1])
                if match:
                    sh, sm, ss, ms = map(int, match.groups()[:4])
                    eh, em, es, ems = map(int, match.groups()[4:])
                    blocks.append({
                        'start': sh * 3600 + sm * 60 + ss + ms / 1000.0,
                        'end': eh * 3600 + em * 60 + es + ems / 1000.0,
                        'text': " ".join(lines[2:]),
                    })
        return blocks
