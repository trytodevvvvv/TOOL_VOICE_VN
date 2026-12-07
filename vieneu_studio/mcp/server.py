#!/usr/bin/env python3
"""
VieNeu-TTS v3 Turbo MCP Server (Model Context Protocol).
Provides standard JSON-RPC tools and resources for AI Agents (Claude Desktop, Cursor, Antigravity, etc.).
"""

import os
import sys
import json
from typing import Optional, List

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from mcp.server.fastmcp import FastMCP

from vieneu_studio.mcp.core import (
    api_list_voices,
    api_get_voice_info,
    api_delete_voice,
    api_rename_voice,
    api_export_voices_zip,
    api_import_voices,
    api_create_voice_standard,
    api_cross_lingual_clone,
    api_mix_voice_morph,
    api_mix_voice_blend,
    api_synthesize_text,
    api_synthesize_srt,
    api_synthesize_dialogue,
    api_synthesize_studio_story,
    api_get_system_status,
    api_set_colab_url,
    api_purge_gpu_cache,
    api_get_non_verbal_library,
    api_manage_pronunciation_lexicon,
)

mcp = FastMCP(
    "VieNeu-TTS Engine",
    instructions=(
        "Hệ thống AI TTS & Voice Clone song ngữ Anh–Việt 48kHz (VieNeu-TTS v3 Turbo Enhanced). "
        "Hỗ trợ 23+ giọng Preset tích hợp sẵn, clone giọng từ mẫu 3–8 giây, biến thể giọng, lồng tiếng SRT và bản tin đa nhân vật."
    ),
)


# ==============================================================================
# GROUP 1: VOICE PROFILES & CLONING TOOLS
# ==============================================================================

@mcp.tool()
def list_voices(language_code: Optional[str] = None) -> dict:
    """
    Liệt kê 23+ giọng Preset tích hợp sẵn của VieNeu-TTS v3 Turbo và toàn bộ voice profile (.pt) đã clone.
    Dùng tên giọng trong trường `voice_name` (ví dụ '[Preset] Minh Đức (Nam · Bắc · Tin tức · Đọc báo)' hoặc 'preset:Minh Đức') khi gọi synthesize_text.
    """
    return api_list_voices(language_code=language_code)


@mcp.tool()
def get_voice_info(voice_name: str) -> dict:
    """Lấy thông tin chi tiết của một giọng Preset VieNeu hoặc voice profile .pt."""
    return api_get_voice_info(voice_name)


@mcp.tool()
def create_voice_standard(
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
    """
    Tạo một profile giọng mẫu VieNeu 48kHz (.pt) từ clip âm thanh tham chiếu (khuyên dùng đoạn sạch 3–8 giây).
    """
    return api_create_voice_standard(
        voice_name=voice_name,
        audio_file_path=audio_file_path,
        ref_text=ref_text,
        auto_transcribe=auto_transcribe,
        smart_trim=smart_trim,
        denoise=denoise,
        rms_normalize=rms_normalize,
        studio_mastering=studio_mastering,
        colab_url=colab_url,
    )


@mcp.tool()
def cross_lingual_clone(
    new_voice_name: str,
    source_voice_name: str,
    target_language: str,
    calibration_text: str = "",
    speed: float = 1.0,
    guidance_scale: float = 2.0,
    denoise: bool = True,
    colab_url: str = "",
) -> dict:
    """Chuyển thể giọng gốc (Preset hoặc .pt VieNeu) sang ngôn ngữ đích và lưu thành profile 48kHz mới."""
    return api_cross_lingual_clone(
        new_voice_name=new_voice_name,
        source_voice_name=source_voice_name,
        target_language=target_language,
        calibration_text=calibration_text,
        speed=speed,
        guidance_scale=guidance_scale,
        denoise=denoise,
        colab_url=colab_url,
    )


@mcp.tool()
def mix_voice_morph(
    new_voice_name: str,
    source_voice_name: str,
    pitch_steps: float = 0.0,
    formant_ratio: float = 1.0,
    instruct: str = "",
    speed: float = 1.0,
    calibration_text: str = "",
    colab_url: str = "",
) -> dict:
    """Biến thể 1 giọng (Voice Morphing) bằng dịch Pitch và âm sắc vòm họng Formant ở 48kHz."""
    return api_mix_voice_morph(
        new_voice_name=new_voice_name,
        source_voice_name=source_voice_name,
        pitch_steps=pitch_steps,
        formant_ratio=formant_ratio,
        instruct=instruct,
        speed=speed,
        calibration_text=calibration_text,
        colab_url=colab_url,
    )


@mcp.tool()
def mix_voice_blend(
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
    """Lai trộn speaker embedding giữa 2 giọng VieNeu (.pt) theo tỷ lệ phần trăm."""
    return api_mix_voice_blend(
        new_voice_name=new_voice_name,
        voice_a_name=voice_a_name,
        voice_b_name=voice_b_name,
        blend_ratio=blend_ratio,
        calibration_text=calibration_text,
        pitch_steps=pitch_steps,
        formant_ratio=formant_ratio,
        speed=speed,
        colab_url=colab_url,
    )


# ==============================================================================
# GROUP 1B: VOICE LIBRARY MANAGEMENT TOOLS
# ==============================================================================

@mcp.tool()
def delete_voice(voice_name: str) -> dict:
    """Xóa hoàn toàn một voice profile .pt khỏi Thư Viện Giọng Nói."""
    return api_delete_voice(voice_name=voice_name)


@mcp.tool()
def rename_voice(old_name: str, new_name: str) -> dict:
    """Đổi tên một voice profile .pt trong Thư Viện Giọng Nói."""
    return api_rename_voice(old_name=old_name, new_name=new_name)


@mcp.tool()
def export_voices_zip(voice_names: Optional[List[str]] = None, output_zip_path: Optional[str] = None) -> dict:
    """Đóng gói và xuất danh sách voice profile .pt thành file nén .zip."""
    return api_export_voices_zip(voice_names=voice_names, output_zip_path=output_zip_path)


@mcp.tool()
def import_voices(file_path: str) -> dict:
    """Nhập profile giọng từ file sao lưu .zip hoặc file .pt vào Thư Viện Giọng Nói."""
    return api_import_voices(file_path=file_path)


# ==============================================================================
# GROUP 2: SPEECH SYNTHESIS & DUBBING TOOLS (48kHz VIENEU-TTS)
# ==============================================================================

@mcp.tool()
def synthesize_text(
    text: str,
    voice_name: str = "[Preset] Minh Đức (Nam · Bắc · Tin tức · Đọc báo)",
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
    """
    Tổng hợp giọng đọc VieNeu 48kHz chất lượng phòng thu từ văn bản.
    - voice_name: Chọn Preset (vd 'preset:Minh Đức', '[Preset] Minh Đức (...)') hoặc tên giọng clone .pt.
    - temperature (0.5-1.1), top_p (0.8-1.0), top_k (15-50), repetition_penalty (1.1-1.35): Kiểm soát độ tự nhiên & chống lặp từ.
    - Hỗ trợ thẻ [cười], [thở dài], [hắng giọng] và [pause:0.5s].
    """
    return api_synthesize_text(
        text=text,
        voice_name=voice_name,
        output_file_path=output_file_path,
        speed=speed,
        instruct=instruct,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        use_ref_codes=use_ref_codes,
        steps=steps,
        guidance_scale=guidance_scale,
        language=language,
        denoise=denoise,
        sentence_pause=sentence_pause,
        paragraph_pause=paragraph_pause,
        colab_url=colab_url,
    )


@mcp.tool()
def synthesize_srt(
    srt_file_path_or_content: str,
    voice_name: str = "[Preset] Minh Đức (Nam · Bắc · Tin tức · Đọc báo)",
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
    """Lồng tiếng tự động khớp từng giây theo phụ đề SRT ở chuẩn 48kHz."""
    return api_synthesize_srt(
        srt_file_path_or_content=srt_file_path_or_content,
        voice_name=voice_name,
        output_file_path=output_file_path,
        speed_factor=speed_factor,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        steps=steps,
        language=language,
        colab_url=colab_url,
    )


@mcp.tool()
def synthesize_dialogue(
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
    """Tổng hợp hội thoại đối đáp 2 nhân vật (1: ..., 2: ...) ở chuẩn 48kHz."""
    return api_synthesize_dialogue(
        dialogue_script=dialogue_script,
        speaker_1_voice=speaker_1_voice,
        speaker_2_voice=speaker_2_voice,
        output_file_path=output_file_path,
        speaker_pause=speaker_pause,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        steps=steps,
        speed=speed,
        colab_url=colab_url,
    )


@mcp.tool()
def synthesize_studio_story(
    story_script: str,
    characters: Optional[List[dict]] = None,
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
    """Sản xuất kịch bản đa nhân vật (#1, #2, #3...) xuất file tách lẻ + Master 48kHz."""
    return api_synthesize_studio_story(
        story_script=story_script,
        characters=characters,
        output_dir=output_dir,
        naming_format=naming_format,
        merge_master=merge_master,
        pause_duration=pause_duration,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        steps=steps,
        guidance_scale=guidance_scale,
        colab_url=colab_url,
    )


# ==============================================================================
# GROUP 3: SYSTEM, HARDWARE & COLAB MANAGEMENT TOOLS
# ==============================================================================

@mcp.tool()
def get_system_status() -> dict:
    """Kiểm tra trạng thái máy chủ VieNeu GPU Colab/Kaggle, sample rate 48kHz và số lượng giọng."""
    return api_get_system_status()


@mcp.tool()
def set_colab_url(colab_url: str) -> dict:
    """Cập nhật link Cloudflare trycloudflare.com mới cho toàn bộ hệ thống."""
    return api_set_colab_url(colab_url=colab_url)


@mcp.tool()
def purge_gpu_cache(colab_url: str = "") -> dict:
    """Dọn dẹp bộ nhớ đệm VRAM trên GPU Colab/Kaggle."""
    return api_purge_gpu_cache(colab_url=colab_url)


# ==============================================================================
# GROUP 4: NON-VERBAL STUDIO & PRONUNCIATION CONTROL
# ==============================================================================

@mcp.tool()
def get_non_verbal_library() -> dict:
    """Tra cứu 3 thẻ biểu cảm gốc VieNeu ([cười], [thở dài], [hắng giọng]) và thẻ ngắt nhịp [pause:Xs]."""
    return api_get_non_verbal_library()


@mcp.tool()
def manage_pronunciation_lexicon(
    action: str = "list",
    word: Optional[str] = None,
    reading: Optional[str] = None,
) -> dict:
    """Quản lý từ điển phát âm toàn cục (action: 'list', 'add', 'delete', 'clear')."""
    return api_manage_pronunciation_lexicon(action=action, word=word, reading=reading)


# ==============================================================================
# MCP RESOURCES & PROMPTS
# ==============================================================================

@mcp.resource("vieneu://voices")
def resource_voices() -> str:
    """Tài nguyên danh sách giọng đọc Preset VieNeu & Clone dạng JSON."""
    data = api_list_voices()
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.resource("vieneu://status")
def resource_status() -> str:
    """Tài nguyên thông tin trạng thái hệ thống VieNeu-TTS GPU dạng JSON."""
    data = api_get_system_status()
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.prompt()
def narration_storytelling(topic: str, language: str = "vi") -> str:
    """Kịch bản mẫu hướng dẫn LLM tạo bản tin bóng đá / truyện kể truyền cảm qua VieNeu MCP."""
    return f"""Bạn là chuyên gia sản xuất audio YouTube 48kHz về chủ đề: '{topic}'.
Hãy thực hiện các bước sau với VieNeu-TTS MCP:
1. Gọi tool `list_voices` để xem 23+ giọng Preset VieNeu (ví dụ 'preset:Minh Đức', 'preset:Minh Triết', 'preset:Mai Anh') hoặc giọng clone phù hợp ngôn ngữ '{language}'.
2. Soạn kịch bản tự nhiên, không cần viết sai chính tả tên tiếng Anh (VieNeu đọc chuẩn Derby, Arsenal, Tottenham, VAR, AC Milan), có thể chèn [cười], [thở dài], [hắng giọng] hoặc [pause:0.5s].
3. Gọi tool `synthesize_text` với voice_name đã chọn (temperature=0.72 cho tin bóng đá, 0.80 cho kể chuyện, top_p=0.95, top_k=25, repetition_penalty=1.20).
4. Trả về đường dẫn file audio .wav 48kHz kết quả cho người dùng.
"""


def main():
    import argparse
    parser = argparse.ArgumentParser(description="VieNeu-TTS v3 Turbo Model Context Protocol (MCP) Server")
    parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio", help="Giao thức truyền tải (stdio hoặc sse)")
    parser.add_argument("--port", type=int, default=8000, help="Cổng mạng khi chạy transport sse (mặc định 8000)")
    args = parser.parse_args()

    if args.transport == "sse":
        print(f"[VieNeu MCP] Khởi chạy máy chủ SSE tại cổng {args.port}...")
        mcp.settings.port = args.port
        mcp.run(transport="sse")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
