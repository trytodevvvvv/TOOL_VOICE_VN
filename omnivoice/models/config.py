"""
Lightweight configuration and data containers for VieNeu-TTS v3 Turbo Desktop.
Contains zero heavy dependencies for ultra-fast startup and memory efficiency.
"""
from dataclasses import dataclass, fields
from typing import Any
import sys
import types


@dataclass
class VoiceClonePrompt:
    ref_audio_tokens: Any  # Legacy OmniVoice compatibility container
    ref_text: str
    ref_rms: float = 0.1


VoiceClonePrompt.__module__ = "omnivoice.models.omnivoice"


@dataclass
class VieNeuGenerationConfig:
    # Core VieNeu-TTS v3 Turbo sampling controls
    temperature: float = 0.80
    top_p: float = 0.95
    top_k: int = 25
    repetition_penalty: float = 1.20
    use_ref_codes: bool = True
    denoise: bool = True
    # Backward-compatible studio fields preserved for saved workflows & UI callers
    num_step: int = 32
    guidance_scale: float = 2.0
    t_shift: float = 0.1
    layer_penalty_factor: float = 5.0
    position_temperature: float = 3.0
    class_temperature: float = 0.0
    preprocess_prompt: bool = True
    postprocess_output: bool = True
    audio_chunk_duration: float = 300.0
    audio_chunk_threshold: float = 300.0

    @classmethod
    def from_dict(cls, kwargs_dict):
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in (kwargs_dict or {}).items() if k in valid_keys}
        return cls(**filtered)


OmniVoiceGenerationConfig = VieNeuGenerationConfig
VieNeuGenerationConfig.__module__ = "omnivoice.models.omnivoice"

if "omnivoice.models.omnivoice" not in sys.modules:
    _stub = types.ModuleType("omnivoice.models.omnivoice")
    _stub.VoiceClonePrompt = VoiceClonePrompt
    _stub.VieNeuGenerationConfig = VieNeuGenerationConfig
    _stub.OmniVoiceGenerationConfig = OmniVoiceGenerationConfig
    sys.modules["omnivoice.models.omnivoice"] = _stub
    try:
        import omnivoice.models
        omnivoice.models.omnivoice = _stub
    except Exception:
        pass
