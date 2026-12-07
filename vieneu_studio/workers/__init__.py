"""
VieNeu-TTS v3 Turbo Background Workers (QThread)
"""
from vieneu_studio.workers.ping_worker import ColabPingWorker, ColabTestConnectionWorker
from vieneu_studio.workers.synthesis_workers import SynthesisWorker, SrtSynthesisWorker
from vieneu_studio.workers.multi_speaker_workers import MultiSpeakerSynthesisWorker, MultiSpeakerStudioWorker
from vieneu_studio.workers.voice_create_workers import (
    VoiceCreateWorker,
    VoicePrepareWorker,
    CrossLingualVoiceWorker,
    MixVoiceWorker,
)

__all__ = [
    "ColabPingWorker",
    "ColabTestConnectionWorker",
    "SynthesisWorker",
    "SrtSynthesisWorker",
    "MultiSpeakerSynthesisWorker",
    "MultiSpeakerStudioWorker",
    "VoiceCreateWorker",
    "VoicePrepareWorker",
    "CrossLingualVoiceWorker",
    "MixVoiceWorker",
]
