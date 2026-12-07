"""
Workflow Tabs module for VieNeu-TTS v3 Turbo Studio
"""
from vieneu_studio.gui.tabs.clone_tab import VoiceCloneTabMixin
from vieneu_studio.gui.tabs.srt_tab import VoiceSrtTabMixin
from vieneu_studio.gui.tabs.podcast_tab import PodcastTabMixin
from vieneu_studio.gui.tabs.studio_tab import StudioTabMixin

__all__ = [
    "VoiceCloneTabMixin",
    "VoiceSrtTabMixin",
    "PodcastTabMixin",
    "StudioTabMixin",
]
