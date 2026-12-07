#!/usr/bin/env python3
"""
VieNeu-TTS v3 Turbo Enhanced Studio (Google Colab & Kaggle GPU Edition)
Desktop GUI Application powered by PySide6 / Qt6.
"""
import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from omnivoice.gui.styles import APP_STYLE
from omnivoice.gui.main_window import MainWindow
from omnivoice.gui.workflow_widget import WorkflowWidget

from omnivoice.workers import (
    MultiSpeakerStudioWorker,
    SynthesisWorker,
    SrtSynthesisWorker,
    MultiSpeakerSynthesisWorker,
    VoiceCreateWorker,
    VoicePrepareWorker,
    CrossLingualVoiceWorker,
    MixVoiceWorker,
    ColabPingWorker,
    ColabTestConnectionWorker,
)

from omnivoice.utils.colab_client import (
    ColabClient,
    load_colab_run_script,
    COLAB_RUN_SCRIPT,
    load_kaggle_run_script,
    KAGGLE_RUN_SCRIPT,
    get_colab_batch_size,
)


def disable_windows_console_quickedit():
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            h_stdin = kernel32.GetStdHandle(-10)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(h_stdin, ctypes.byref(mode)):
                new_mode = (mode.value & ~0x0040) | 0x0080
                kernel32.SetConsoleMode(h_stdin, new_mode)
        except Exception:
            pass


def main():
    disable_windows_console_quickedit()
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
