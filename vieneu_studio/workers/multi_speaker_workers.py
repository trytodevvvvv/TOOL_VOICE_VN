"""
Multi-Speaker Synthesis Workers (Podcast 2-speaker & Studio N-character) for VieNeu-TTS v3 Turbo (48kHz).
"""
import os
import re
import json
import time
import logging
import numpy as np
import soundfile as sf
from PySide6.QtCore import QThread, Signal

from vieneu_studio.utils.voice_utils import (
    sanitize_instruct_input,
    is_preset_voice,
    make_preset_prompt_ref,
    parse_preset_voice_id,
    is_legacy_omnivoice_prompt,
)
from vieneu_studio.utils.studio_constants import STUDIO_EMOTION_MAP
from vieneu_studio.utils.colab_client import get_colab_batch_size, DEFAULT_SAMPLE_RATE


def _load_voice_or_preset(path_or_ref: str, display_label: str = ""):
    for cand in (path_or_ref, display_label):
        if cand and is_preset_voice(cand):
            return make_preset_prompt_ref(cand)

    if path_or_ref and os.path.exists(path_or_ref):
        import torch
        from vieneu_studio.models.config import VoiceClonePrompt  # noqa: F401
        p = torch.load(path_or_ref, map_location="cpu", weights_only=False)
        if is_legacy_omnivoice_prompt(p):
            raise ValueError(
                f"File giọng '{os.path.basename(path_or_ref)}' thuộc định dạng OmniVoice cũ.\n"
                "Vui lòng chuyển sang giọng [Preset] VieNeu hoặc tạo lại Voice mới từ file .wav (3-8s)!"
            )
        return p

    raise FileNotFoundError(
        f"Không tìm thấy profile giọng '{display_label or path_or_ref}'. Vui lòng chọn lại giọng [Preset] hoặc tạo giọng VieNeu mới."
    )


class MultiSpeakerSynthesisWorker(QThread):
    finished = Signal(np.ndarray, int, str)
    progress = Signal(int, str, str)
    segment_done = Signal(int, str)

    def __init__(
        self,
        text,
        spk1_path,
        spk2_path,
        pause_duration,
        kwargs,
        colab_client,
        split_files: bool = False,
        merge_master: bool = True,
        output_dir: str = "",
        naming_format: str = "name_turn",
        spk1_name: str = "",
        spk2_name: str = "",
    ):
        super().__init__()
        self.text = text
        self.spk1_path = spk1_path
        self.spk2_path = spk2_path
        self.pause_duration = float(pause_duration)
        self.kwargs = kwargs
        self.colab_client = colab_client
        self.split_files = bool(split_files)
        self.merge_master = bool(merge_master)
        self.output_dir = output_dir
        self.naming_format = naming_format
        self.spk1_name = spk1_name
        self.spk2_name = spk2_name
        self.generated_files = []
        self._is_running = True

    def stop(self):
        self._is_running = False

    @staticmethod
    def parse_dialogue(text: str) -> list:
        pattern = re.compile(
            r'(\[\s*(?:speaker\s*|spk\s*)?[12]\s*\]|^\s*(?:speaker\s*|spk\s*)[12]\s*[:\-])',
            re.IGNORECASE | re.MULTILINE
        )
        parts = pattern.split(text)
        segments = []
        curr_spk = 1
        for part in parts:
            part_str = part.strip()
            if not part_str:
                continue
            m = re.match(r'\[\s*(?:speaker\s*|spk\s*)?([12])\s*\]|^\s*(?:speaker\s*|spk\s*)([12])\s*[:\-]', part_str, re.IGNORECASE)
            if m:
                curr_spk = int(m.group(1) or m.group(2))
            else:
                segments.append({'speaker': curr_spk, 'text': part_str})
        return segments

    def run(self):
        try:
            self.progress.emit(2, "Parsing", "Đang phân tích kịch bản hội thoại...")
            segments = self.parse_dialogue(self.text)
            if not segments:
                raise ValueError("Không tìm thấy đoạn hội thoại hợp lệ. Vui lòng nhập văn bản kèm thẻ [Speaker 1] hoặc [Speaker 2].")

            total_segments = len(segments)
            self.progress.emit(5, "Loading Voices", "Đang nạp giọng Speaker 1 & Speaker 2...")

            prompt_1 = _load_voice_or_preset(self.spk1_path or "", self.spk1_name or "")
            prompt_2 = prompt_1 if (self.spk1_path == self.spk2_path and self.spk1_name == self.spk2_name) else _load_voice_or_preset(self.spk2_path or "", self.spk2_name or "")

            sampling_rate = DEFAULT_SAMPLE_RATE
            audio_pieces = []
            name_turn_counts = {}

            if self.split_files and self.output_dir:
                os.makedirs(self.output_dir, exist_ok=True)

            raw_spk1_name = (parse_preset_voice_id(self.spk1_name) if is_preset_voice(self.spk1_name) else self.spk1_name.strip()) or (
                os.path.splitext(os.path.basename(self.spk1_path))[0] if self.spk1_path and not is_preset_voice(self.spk1_path) else "Speaker_1"
            )
            raw_spk2_name = (parse_preset_voice_id(self.spk2_name) if is_preset_voice(self.spk2_name) else self.spk2_name.strip()) or (
                os.path.splitext(os.path.basename(self.spk2_path))[0] if self.spk2_path and not is_preset_voice(self.spk2_path) else "Speaker_2"
            )
            clean_spk1 = re.sub(r'[^\w\-_\.]', '_', raw_spk1_name.strip()) or "Speaker_1"
            clean_spk2 = re.sub(r'[^\w\-_\.]', '_', raw_spk2_name.strip()) or "Speaker_2"

            def _load_meta_instruct(path):
                if not path or is_preset_voice(path):
                    return ""
                meta_p = os.path.splitext(path)[0] + ".json"
                if os.path.exists(meta_p):
                    try:
                        with open(meta_p, "r", encoding="utf-8") as f:
                            return sanitize_instruct_input(json.load(f).get("instruct", ""))
                    except Exception:
                        pass
                return ""

            spk1_instruct = _load_meta_instruct(self.spk1_path)
            spk2_instruct = _load_meta_instruct(self.spk2_path)
            voices_prompts = {"spk1": prompt_1, "spk2": prompt_2}
            batch_size = (
                self.colab_client.get_effective_batch_size()
                if hasattr(self.colab_client, "get_effective_batch_size")
                else get_colab_batch_size()
            )

            for b_start in range(0, total_segments, batch_size):
                if not self._is_running:
                    self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                    return

                b_end = min(b_start + batch_size, total_segments)
                batch_segs = segments[b_start:b_end]
                pct = int(10 + (b_start / total_segments) * 80)
                first_prev = batch_segs[0]['text'][:28] + ("..." if len(batch_segs[0]['text']) > 28 else "")
                self.progress.emit(
                    pct,
                    "Synthesizing",
                    f'[Colab GPU · Batch {len(batch_segs)}] Đoạn {b_start + 1}..{b_end}/{total_segments}: "{first_prev}"'
                )

                if hasattr(self.colab_client, "generate_studio_batch"):
                    batch_items = []
                    for seg in batch_segs:
                        spk_num = seg['speaker']
                        p_ref = prompt_1 if spk_num == 1 else prompt_2
                        pv = p_ref[len("preset:"):] if isinstance(p_ref, str) and p_ref.startswith("preset:") else ""
                        base_inst = self.kwargs.get("instruct") or (spk1_instruct if spk_num == 1 else spk2_instruct)
                        batch_items.append({
                            "text": seg['text'],
                            "voice_key": "spk1" if spk_num == 1 else "spk2",
                            "preset_voice": pv,
                            "speed": float(self.kwargs.get("speed", 1.0)),
                            "instruct": sanitize_instruct_input(base_inst) if base_inst else None,
                        })
                    batch_outputs = self.colab_client.generate_studio_batch(batch_items, voices_prompts, **self.kwargs)
                else:
                    batch_outputs = []
                    for seg in batch_segs:
                        spk_num = seg['speaker']
                        seg_kwargs = self.kwargs.copy()
                        seg_kwargs['voice_clone_prompt'] = prompt_1 if spk_num == 1 else prompt_2
                        current_instruct = spk1_instruct if spk_num == 1 else spk2_instruct
                        if current_instruct and not seg_kwargs.get("instruct"):
                            seg_kwargs["instruct"] = sanitize_instruct_input(current_instruct)
                        elif seg_kwargs.get("instruct"):
                            seg_kwargs["instruct"] = sanitize_instruct_input(seg_kwargs["instruct"])
                        a_np, s_r = self.colab_client.generate(seg['text'], **seg_kwargs)
                        if a_np.dtype == np.int16:
                            a_np = a_np.astype(np.float32) / 32768.0
                        batch_outputs.append((a_np, s_r))

                for offset, (audio_np, sr) in enumerate(batch_outputs):
                    idx = b_start + offset
                    global_seq = idx + 1
                    spk_num = batch_segs[offset]['speaker']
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

                    if self.split_files and self.output_dir:
                        clean_name = clean_spk1 if spk_num == 1 else clean_spk2
                        name_turn_counts[clean_name] = name_turn_counts.get(clean_name, 0) + 1
                        file_turn_idx = name_turn_counts[clean_name]
                        filename = f"{global_seq:03d}_{clean_name}_{file_turn_idx}.wav" if self.naming_format == "seq_name_turn" else f"{clean_name}_{file_turn_idx}.wav"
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

            if not self._is_running:
                self.finished.emit(np.array([], dtype=np.int16), 0, "Stopped by user")
                return

            if self.merge_master and audio_pieces:
                self.progress.emit(95, "Stitching Audio", "Đang ghép nối toàn bộ đoạn hội thoại Podcast...")
                waveform = np.clip(np.concatenate(audio_pieces) * 32767, -32768, 32767).astype(np.int16)
            else:
                waveform = np.array([], dtype=np.int16)

            self.progress.emit(100, "Done", f"Đã hoàn thành {total_segments} đoạn hội thoại!")
            self.finished.emit(waveform, sampling_rate, "")

        except Exception as e:
            logging.exception("Multi-speaker synthesis error")
            self.finished.emit(np.array([], dtype=np.int16), 0, str(e))


class MultiSpeakerStudioWorker(QThread):
    finished = Signal(list, str, str)
    progress = Signal(int, str, str)
    segment_done = Signal(int, str)

    def __init__(self, text: str, roster: list, output_dir: str, naming_format: str,
                 merge_full: bool, pause_duration: float, kwargs: dict, colab_client):
        super().__init__()
        self.text = text
        self.roster = roster
        self.output_dir = output_dir
        self.naming_format = naming_format
        self.merge_full = merge_full
        self.pause_duration = float(pause_duration)
        self.kwargs = kwargs
        self.colab_client = colab_client
        self.qa_warnings = []
        self._is_running = True

    def stop(self):
        self._is_running = False

    @staticmethod
    def parse_script(text: str) -> list:
        lines = text.strip().splitlines()
        segments = []
        pattern = re.compile(
            r'^(?:\[\s*(?:speaker\s*|spk\s*)?#?(\d+)\s*\]|#(\d+)\s*[:\-]?|(?:speaker\s*|spk\s*)(\d+)\s*[:\-]|(\d+)\s*[:\-])\s*(.*)$',
            re.IGNORECASE
        )
        current_speaker = 1
        speaker_turns = {}
        global_seq = 1

        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue
            m = pattern.match(line_str)
            if m:
                spk_str = m.group(1) or m.group(2) or m.group(3) or m.group(4)
                current_speaker = int(spk_str)
                content = m.group(5).strip()
            else:
                content = line_str
            if not content:
                continue
            speaker_turns[current_speaker] = speaker_turns.get(current_speaker, 0) + 1
            segments.append({
                'global_seq': global_seq,
                'speaker_id': current_speaker,
                'turn_idx': speaker_turns[current_speaker],
                'text': content,
            })
            global_seq += 1

        return segments

    def run(self):
        try:
            self.progress.emit(2, "Parsing", "Đang phân tích kịch bản đa nhân vật Multi-speaker Studio...")
            segments = self.parse_script(self.text)
            if not segments:
                raise ValueError("Không tìm thấy kịch bản hợp lệ. Vui lòng nhập văn bản theo cú pháp #1, #2, #3... trước mỗi câu thoại.")

            total_segments = len(segments)
            roster_map = {item["id"]: item for item in self.roster if item.get("id") is not None}

            missing_ids = {f"#{seg['speaker_id']}" for seg in segments if seg['speaker_id'] not in roster_map}
            if missing_ids:
                raise ValueError(f"Các nhân vật sau có trong kịch bản nhưng chưa được thêm vào Bảng Phân Vai: {', '.join(sorted(missing_ids))}")

            os.makedirs(self.output_dir, exist_ok=True)
            self.progress.emit(5, "Loading Voices", "Đang nạp giọng Preset & profile .pt cho các nhân vật...")

            loaded_prompts = {}
            voice_key_map = {}
            for cid, char_info in roster_map.items():
                vpath = (char_info.get("voice_path") or "").strip()
                vname = (char_info.get("voice") or "").strip()
                vkey = vpath or vname
                voice_key_map[cid] = vkey
                if vkey and vkey not in loaded_prompts:
                    try:
                        loaded_prompts[vkey] = _load_voice_or_preset(vpath, vname)
                    except Exception as e:
                        raise ValueError(f"Nhân vật #{cid} ({char_info.get('name', '')}): {e}")

            def _load_meta_instruct(path):
                if not path or is_preset_voice(path):
                    return ""
                meta_p = os.path.splitext(path)[0] + ".json"
                if os.path.exists(meta_p):
                    try:
                        with open(meta_p, "r", encoding="utf-8") as f:
                            return sanitize_instruct_input(json.load(f).get("instruct", ""))
                    except Exception:
                        pass
                return ""

            sampling_rate = DEFAULT_SAMPLE_RATE
            generated_files = []
            audio_pieces = []
            name_turn_counts = {}
            batch_size = (
                self.colab_client.get_effective_batch_size()
                if hasattr(self.colab_client, "get_effective_batch_size")
                else get_colab_batch_size()
            )

            for b_start in range(0, total_segments, batch_size):
                if not self._is_running:
                    self.finished.emit(generated_files, "", "Quá trình đã dừng bởi người dùng.")
                    return

                b_end = min(b_start + batch_size, total_segments)
                batch_segs = segments[b_start:b_end]
                pct = int(10 + (b_start / total_segments) * 80)

                first_seg = batch_segs[0]
                first_info = roster_map[first_seg['speaker_id']]
                first_vpath = first_info.get("voice_path", "")
                first_vlabel = first_info.get("voice", "").strip() or (os.path.splitext(os.path.basename(first_vpath))[0] if first_vpath else f"Speaker_{first_seg['speaker_id']}")
                preview = first_seg['text'][:28] + ("..." if len(first_seg['text']) > 28 else "")

                self.progress.emit(
                    pct,
                    "Synthesizing",
                    f'[Colab GPU · Batch {len(batch_segs)}] Câu {b_start + 1}..{b_end}/{total_segments} (#{first_seg["speaker_id"]} {first_vlabel}): "{preview}"'
                )

                batch_items = []
                for seg in batch_segs:
                    spk_id = seg['speaker_id']
                    char_info = roster_map[spk_id]
                    vkey = voice_key_map[spk_id]
                    p_ref = loaded_prompts.get(vkey)
                    pv = p_ref[len("preset:"):] if isinstance(p_ref, str) and p_ref.startswith("preset:") else ""
                    char_speed = float(char_info.get("speed", 1.0))
                    char_instruct = char_info.get("instruct", "").strip()

                    resolved_inst = None
                    if char_instruct:
                        prompt_instruct = STUDIO_EMOTION_MAP.get(char_instruct, char_instruct)
                        if prompt_instruct:
                            resolved_inst = sanitize_instruct_input(prompt_instruct)
                    else:
                        meta_inst = _load_meta_instruct(char_info.get("voice_path", ""))
                        if meta_inst and not self.kwargs.get("instruct"):
                            resolved_inst = sanitize_instruct_input(meta_inst)
                        elif self.kwargs.get("instruct"):
                            resolved_inst = sanitize_instruct_input(self.kwargs["instruct"])

                    batch_items.append({
                        "text": seg['text'],
                        "voice_key": vkey,
                        "preset_voice": pv,
                        "speed": char_speed,
                        "instruct": resolved_inst,
                    })

                if hasattr(self.colab_client, "generate_studio_batch"):
                    batch_outputs = self.colab_client.generate_studio_batch(batch_items, loaded_prompts, **self.kwargs)
                    for w_item in (getattr(self.colab_client, "last_batch_qa_warnings", []) or []):
                        self.qa_warnings.append({
                            "seq": b_start + int(w_item.get("index", 0)) + 1,
                            "score": float(w_item.get("score", 0.0)),
                            "reasons": list(w_item.get("reasons", []) or []),
                        })
                else:
                    batch_outputs = []
                    for seg, b_it in zip(batch_segs, batch_items):
                        seg_kwargs = self.kwargs.copy()
                        vkey = b_it["voice_key"]
                        if vkey in loaded_prompts:
                            seg_kwargs['voice_clone_prompt'] = loaded_prompts[vkey]
                        if b_it.get("preset_voice"):
                            seg_kwargs['preset_voice'] = b_it["preset_voice"]
                        seg_kwargs['speed'] = b_it["speed"]
                        if b_it["instruct"]:
                            seg_kwargs['instruct'] = b_it["instruct"]
                        a_np, s_r = self.colab_client.generate(seg['text'], **seg_kwargs)
                        if a_np.dtype == np.int16:
                            a_np = a_np.astype(np.float32) / 32768.0
                        batch_outputs.append((a_np, s_r))

                for offset, (seg, (audio_np, sr)) in enumerate(zip(batch_segs, batch_outputs)):
                    if not self._is_running:
                        self.finished.emit(generated_files, "", "Quá trình đã dừng bởi người dùng.")
                        return

                    idx = b_start + offset
                    spk_id = seg['speaker_id']
                    global_seq = seg['global_seq']
                    char_info = roster_map[spk_id]
                    vpath = char_info.get("voice_path", "")
                    raw_voice = char_info.get("voice", "").strip()
                    if is_preset_voice(raw_voice or vpath):
                        voice_label = parse_preset_voice_id(raw_voice or vpath)
                    else:
                        voice_label = raw_voice or (os.path.splitext(os.path.basename(vpath))[0] if vpath else "")
                    char_name = voice_label or char_info.get("name", "").strip() or f"Speaker_{spk_id}"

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

                    clean_name = re.sub(r'[^\w\-_\.]', '_', char_name.strip()) or f"Speaker_{spk_id}"
                    name_turn_counts[clean_name] = name_turn_counts.get(clean_name, 0) + 1
                    file_turn_idx = name_turn_counts[clean_name]

                    filename = f"{global_seq:03d}_{clean_name}_{file_turn_idx}.wav" if self.naming_format == "seq_name_turn" else f"{clean_name}_{file_turn_idx}.wav"
                    file_path = os.path.join(self.output_dir, filename)
                    sf.write(file_path, audio_save, sampling_rate)

                    generated_files.append(file_path)
                    self.segment_done.emit(global_seq, file_path)

                    if self.merge_full:
                        audio_pieces.append(audio_float)
                        if idx < total_segments - 1 and self.pause_duration > 0:
                            silence_samples = int(self.pause_duration * sampling_rate)
                            if silence_samples > 0:
                                audio_pieces.append(np.zeros(silence_samples, dtype=np.float32))

            if not self._is_running:
                self.finished.emit(generated_files, "", "Quá trình đã dừng bởi người dùng.")
                return

            master_path = ""
            if self.merge_full and audio_pieces:
                self.progress.emit(94, "Stitching Audio", "Đang ghép nối toàn bộ audio thành file Master...")
                waveform = np.clip(np.concatenate(audio_pieces) * 32767, -32768, 32767).astype(np.int16)
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                master_path = os.path.join(self.output_dir, f"full_story_master_{timestamp}.wav")
                sf.write(master_path, waveform, sampling_rate)

            self.progress.emit(100, "Done", f"Đã xuất thành công {len(generated_files)} file audio kịch bản!")
            self.finished.emit(generated_files, master_path, "")

        except Exception as e:
            self.finished.emit([], "", str(e))
