"""
WorkflowWidget representing an independent VieNeu-TTS v3 Turbo pipeline session.
"""
import os
import time
import soundfile as sf
import numpy as np

from PySide6.QtCore import Qt, Signal, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QLineEdit, QPlainTextEdit, QFileDialog, QMessageBox, QGroupBox,
    QProgressBar, QApplication, QTabWidget, QFrame, QSizePolicy
)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput

from vieneu_studio.gui.styles import (
    ensure_ui_assets, apply_elevated_shadow,
    get_theme_tokens, get_status_badge_stylesheet
)
from vieneu_studio.gui.dialogs import AboutDialog
from vieneu_studio.utils.colab_client import (
    ColabClient, load_colab_run_script, COLAB_RUN_SCRIPT,
    load_kaggle_run_script, KAGGLE_RUN_SCRIPT, get_colab_batch_size,
    EXPECTED_SERVER_VERSION, get_saved_hf_token, inject_hf_token_into_script,
)
from vieneu_studio.utils.voice_utils import (
    set_server_preset_voices,
    get_combined_voice_choices,
    is_preset_voice,
    format_preset_display_name,
    VIENEU_SAMPLING_PRESETS,
)
from vieneu_studio.workers import ColabPingWorker
from vieneu_studio.gui.tabs import VoiceCloneTabMixin, VoiceSrtTabMixin, PodcastTabMixin, StudioTabMixin


class WorkflowWidget(QWidget, VoiceCloneTabMixin, VoiceSrtTabMixin, PodcastTabMixin, StudioTabMixin):
    status_updated = Signal(int, str, str)  # workflow_id, status_code, detail

    _SRT_LAZY_PREFIXES = (
        "txt_srt_", "cb_srt_", "btn_srt_", "btn_browse_srt", "grp_srt_",
        "chk_srt_", "slider_srt_", "lbl_srt_", "table_srt_", "btn_start_srt_",
        "btn_stop_srt_", "btn_add_srt_", "btn_remove_srt_", "btn_clear_srt_", "srt_splitter",
    )
    _MULTI_LAZY_PREFIXES = (
        "txt_multi_", "cb_multi_", "btn_multi_", "btn_insert_spk", "grp_multi_",
        "chk_multi_", "slider_multi_", "lbl_multi_", "table_multi_", "btn_start_multi_",
        "btn_stop_multi_", "btn_add_multi_", "btn_remove_multi_", "btn_clear_multi_", "podcast_splitter",
    )
    _STUDIO_LAZY_PREFIXES = (
        "txt_studio_", "cb_studio_", "btn_studio_", "chk_studio_", "spin_studio_",
        "lbl_studio_", "table_studio_", "list_studio_", "studio_splitter",
        "studio_right_splitter", "roster_header_frame",
    )

    def __init__(self, workflow_id: int, workflow_name: str, parent=None):
        super().__init__(parent)
        self.workflow_id = workflow_id
        self.workflow_name = workflow_name

        self.last_output_path = ""
        self.colab_url = ""
        self.colab_client = ColabClient()
        self.default_output_dir = os.path.abspath(os.path.join("user_data", "vieneu", "outputs"))

        self.saved_voice_name = ""
        self.saved_speaker_1 = ""
        self.saved_speaker_2 = ""
        self._built_tabs = set()
        self._building_tab = False
        self._pending_tab_data = {}

        self.script_queue = []
        self.is_queue_running = False
        self.queue_current_index = -1

        self.srt_queue = []
        self.is_srt_queue_running = False
        self.srt_queue_current_index = -1

        self.multi_queue = []
        self.is_multi_queue_running = False
        self.multi_queue_current_index = -1

        self.start_time = None
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.timeout.connect(self.update_elapsed)
        self.fake_progress_timer = QTimer(self)
        self.fake_progress_timer.timeout.connect(self.update_fake_progress)
        self.fake_progress_val = 0

        self._is_initializing = True
        self._cached_voice_names = None
        self.studio_player = None
        self.studio_audio_output = None
        self.studio_worker = None

        ensure_ui_assets()
        self.init_ui()
        self.set_colab_badge_status("disconnected")
        self._is_initializing = False

    def __getattr__(self, name: str):
        if name.startswith("_") or self.__dict__.get("_building_tab", False):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        built = self.__dict__.get("_built_tabs")
        if built is not None:
            if 1 not in built and name.startswith(self._SRT_LAZY_PREFIXES):
                self.ensure_tab_built(1)
                if name in self.__dict__:
                    return self.__dict__[name]
            elif 2 not in built and name.startswith(self._MULTI_LAZY_PREFIXES):
                self.ensure_tab_built(2)
                if name in self.__dict__:
                    return self.__dict__[name]
            elif 3 not in built and name.startswith(self._STUDIO_LAZY_PREFIXES):
                self.ensure_tab_built(3)
                if name in self.__dict__:
                    return self.__dict__[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def ensure_studio_player(self):
        if self.studio_player is None:
            self.studio_player = QMediaPlayer(self)
            self.studio_audio_output = QAudioOutput(self)
            self.studio_player.setAudioOutput(self.studio_audio_output)
        return self.studio_player

    def save_parent_workflows(self):
        if getattr(self, "_is_initializing", False):
            return
        mw = self.window()
        if hasattr(mw, 'schedule_save_workflows_config'):
            mw.schedule_save_workflows_config()
        elif hasattr(mw, 'save_workflows_config'):
            mw.save_workflows_config()

    def on_voice_selected(self, index):
        self.saved_voice_name = self.cb_created_voice.currentText().strip()
        if 1 in self._built_tabs and hasattr(self, 'cb_srt_created_voice'):
            idx = self.cb_srt_created_voice.findText(self.saved_voice_name)
            if idx >= 0:
                self.cb_srt_created_voice.blockSignals(True)
                self.cb_srt_created_voice.setCurrentIndex(idx)
                self.cb_srt_created_voice.blockSignals(False)
        self.save_parent_workflows()

    def on_srt_voice_selected(self, index):
        self.saved_voice_name = self.cb_srt_created_voice.currentText().strip()
        if hasattr(self, 'cb_created_voice'):
            idx = self.cb_created_voice.findText(self.saved_voice_name)
            if idx >= 0:
                self.cb_created_voice.blockSignals(True)
                self.cb_created_voice.setCurrentIndex(idx)
                self.cb_created_voice.blockSignals(False)
        self.save_parent_workflows()

    def on_output_dir_edited(self):
        txt = self.txt_output_wav.text().strip()
        if 1 in self._built_tabs and hasattr(self, 'txt_srt_output_wav'):
            self.txt_srt_output_wav.setText(txt)
        if 2 in self._built_tabs and hasattr(self, 'txt_multi_output_wav'):
            self.txt_multi_output_wav.setText(txt)
        if 3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav'):
            self.txt_studio_output_wav.setText(txt)
        self.save_parent_workflows()

    def on_srt_output_dir_edited(self):
        txt = self.txt_srt_output_wav.text().strip()
        if hasattr(self, 'txt_output_wav'):
            self.txt_output_wav.setText(txt)
        if 2 in self._built_tabs and hasattr(self, 'txt_multi_output_wav'):
            self.txt_multi_output_wav.setText(txt)
        if 3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav'):
            self.txt_studio_output_wav.setText(txt)
        self.save_parent_workflows()

    def on_multi_output_dir_edited(self):
        txt = self.txt_multi_output_wav.text().strip()
        if hasattr(self, 'txt_output_wav'):
            self.txt_output_wav.setText(txt)
        if 1 in self._built_tabs and hasattr(self, 'txt_srt_output_wav'):
            self.txt_srt_output_wav.setText(txt)
        if 3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav'):
            self.txt_studio_output_wav.setText(txt)
        self.save_parent_workflows()

    def on_studio_output_dir_edited(self):
        txt = self.txt_studio_output_wav.text().strip() if (3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav')) else ""
        if txt:
            if hasattr(self, 'txt_output_wav'):
                self.txt_output_wav.setText(txt)
            if 1 in self._built_tabs and hasattr(self, 'txt_srt_output_wav'):
                self.txt_srt_output_wav.setText(txt)
            if 2 in self._built_tabs and hasattr(self, 'txt_multi_output_wav'):
                self.txt_multi_output_wav.setText(txt)
            self.save_parent_workflows()

    def on_multi_spk1_selected(self, index):
        self.saved_speaker_1 = self.cb_multi_speaker_1.currentText().strip()
        self.save_parent_workflows()

    def on_multi_spk2_selected(self, index):
        self.saved_speaker_2 = self.cb_multi_speaker_2.currentText().strip()
        self.save_parent_workflows()

    def _sync_slider_across_tabs(self, value: int, fmt_fn, targets: list):
        text_val = fmt_fn(value)
        for tab_idx, s_attr, l_attr in targets:
            if tab_idx is not None and tab_idx not in self._built_tabs:
                continue
            lbl = getattr(self, l_attr, None)
            if lbl is not None:
                lbl.setText(text_val)
            sld = getattr(self, s_attr, None)
            if sld is not None and sld.value() != value:
                sld.blockSignals(True)
                sld.setValue(value)
                sld.blockSignals(False)

    def _sync_check_across_tabs(self, checked: bool, targets: list):
        for tab_idx, c_attr in targets:
            if tab_idx is not None and tab_idx not in self._built_tabs:
                continue
            chk = getattr(self, c_attr, None)
            if chk is not None and chk.isChecked() != bool(checked):
                chk.blockSignals(True)
                chk.setChecked(bool(checked))
                chk.blockSignals(False)
        self.save_parent_workflows()

    # Speed sync
    _SPEED_TARGETS = [(None, "slider_speed", "lbl_speed"), (1, "slider_srt_speed", "lbl_srt_speed"), (2, "slider_multi_speed", "lbl_multi_speed")]
    def on_speed_value_changed(self, v): self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._SPEED_TARGETS)
    def on_srt_speed_value_changed(self, v): self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._SPEED_TARGETS)
    def on_multi_speed_value_changed(self, v): self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._SPEED_TARGETS)

    def _sync_prosody_preset_combo(self):
        if getattr(self, "_applying_prosody_preset", False) or not hasattr(self, "cb_prosody_preset"):
            return
        if not (hasattr(self, "slider_temp") and hasattr(self, "slider_top_p") and hasattr(self, "slider_top_k") and hasattr(self, "slider_rep_penalty")):
            return
        t_val = self.slider_temp.value()
        p_val = self.slider_top_p.value()
        k_val = self.slider_top_k.value()
        r_val = self.slider_rep_penalty.value()
        matched_key = "custom"
        for p_key, p_cfg in VIENEU_SAMPLING_PRESETS.items():
            if (
                t_val == int(round(p_cfg["temperature"] * 100))
                and p_val == int(round(p_cfg["top_p"] * 100))
                and k_val == int(p_cfg["top_k"])
                and r_val == int(round(p_cfg["repetition_penalty"] * 100))
            ):
                matched_key = p_key
                break
        idx = self.cb_prosody_preset.findData(matched_key)
        if idx >= 0 and self.cb_prosody_preset.currentIndex() != idx:
            self.cb_prosody_preset.blockSignals(True)
            self.cb_prosody_preset.setCurrentIndex(idx)
            self.cb_prosody_preset.blockSignals(False)

    # Temperature sync
    _TEMP_TARGETS = [(None, "slider_temp", "lbl_temp"), (1, "slider_srt_temp", "lbl_srt_temp"), (2, "slider_multi_temp", "lbl_multi_temp")]
    def on_temp_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._TEMP_TARGETS)
        self._sync_prosody_preset_combo()
    def on_srt_temp_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._TEMP_TARGETS)
        self._sync_prosody_preset_combo()
    def on_multi_temp_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._TEMP_TARGETS)
        self._sync_prosody_preset_combo()

    # Top-P sync
    _TOPP_TARGETS = [(None, "slider_top_p", "lbl_top_p"), (1, "slider_srt_top_p", "lbl_srt_top_p"), (2, "slider_multi_top_p", "lbl_multi_top_p")]
    def on_top_p_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._TOPP_TARGETS)
        self._sync_prosody_preset_combo()
    def on_srt_top_p_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._TOPP_TARGETS)
        self._sync_prosody_preset_combo()
    def on_multi_top_p_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._TOPP_TARGETS)
        self._sync_prosody_preset_combo()

    # Top-K sync
    _TOPK_TARGETS = [(None, "slider_top_k", "lbl_top_k"), (1, "slider_srt_top_k", "lbl_srt_top_k"), (2, "slider_multi_top_k", "lbl_multi_top_k")]
    def on_top_k_value_changed(self, v):
        self._sync_slider_across_tabs(v, str, self._TOPK_TARGETS)
        self._sync_prosody_preset_combo()
    def on_srt_top_k_value_changed(self, v):
        self._sync_slider_across_tabs(v, str, self._TOPK_TARGETS)
        self._sync_prosody_preset_combo()
    def on_multi_top_k_value_changed(self, v):
        self._sync_slider_across_tabs(v, str, self._TOPK_TARGETS)
        self._sync_prosody_preset_combo()

    # Repetition Penalty sync
    _REP_TARGETS = [(None, "slider_rep_penalty", "lbl_rep_penalty"), (1, "slider_srt_rep_penalty", "lbl_srt_rep_penalty"), (2, "slider_multi_rep_penalty", "lbl_multi_rep_penalty")]
    def on_rep_penalty_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._REP_TARGETS)
        self._sync_prosody_preset_combo()
    def on_srt_rep_penalty_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._REP_TARGETS)
        self._sync_prosody_preset_combo()
    def on_multi_rep_penalty_value_changed(self, v):
        self._sync_slider_across_tabs(v, lambda x: f"{x / 100:.2f}", self._REP_TARGETS)
        self._sync_prosody_preset_combo()

    # Use Ref Codes sync
    _REF_CODE_TARGETS = [(None, "chk_use_ref_codes"), (1, "chk_srt_use_ref_codes"), (2, "chk_multi_use_ref_codes")]
    def on_use_ref_codes_toggled(self, checked): self._sync_check_across_tabs(checked, self._REF_CODE_TARGETS)
    def on_srt_use_ref_codes_toggled(self, checked): self._sync_check_across_tabs(checked, self._REF_CODE_TARGETS)
    def on_multi_use_ref_codes_toggled(self, checked): self._sync_check_across_tabs(checked, self._REF_CODE_TARGETS)

    def on_multi_pause_value_changed(self, v):
        self.lbl_multi_pause.setText(f"{v / 10:.1f}s")

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 2, 4, 4)
        main_layout.setSpacing(6)

        nav_dock = QFrame()
        nav_dock.setObjectName("tabNavDock")
        tab_buttons_layout = QHBoxLayout(nav_dock)
        tab_buttons_layout.setContentsMargins(8, 6, 10, 6)
        tab_buttons_layout.setSpacing(8)

        self.btn_tab_clone = QPushButton("🎙️ Voice Clone")
        self.btn_tab_clone.setProperty("class", "tabNavBtn")
        self.btn_tab_srt = QPushButton("📝 Voice SRT")
        self.btn_tab_srt.setProperty("class", "tabNavBtn")
        self.btn_tab_multi = QPushButton("👥 Multi-speaker")
        self.btn_tab_multi.setProperty("class", "tabNavBtn")
        self.btn_tab_studio = QPushButton("🎭 Multi-speaker-Studio")
        self.btn_tab_studio.setProperty("class", "tabNavBtn")

        for b in (self.btn_tab_clone, self.btn_tab_srt, self.btn_tab_multi, self.btn_tab_studio):
            b.setCheckable(True)
            b.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_tab_clone.setChecked(True)

        self.btn_tab_clone.clicked.connect(lambda: self.switch_tab(0))
        self.btn_tab_srt.clicked.connect(lambda: self.switch_tab(1))
        self.btn_tab_multi.clicked.connect(lambda: self.switch_tab(2))
        self.btn_tab_studio.clicked.connect(lambda: self.switch_tab(3))

        tab_buttons_layout.addWidget(self.btn_tab_clone)
        tab_buttons_layout.addWidget(self.btn_tab_srt)
        tab_buttons_layout.addWidget(self.btn_tab_multi)
        tab_buttons_layout.addWidget(self.btn_tab_studio)
        tab_buttons_layout.addStretch()

        self.lbl_wf_tag = QLabel(f"<b>SESSION:</b> {self.workflow_name}")
        self._apply_wf_tag_style()
        tab_buttons_layout.addWidget(self.lbl_wf_tag)

        main_layout.addWidget(nav_dock)
        apply_elevated_shadow(nav_dock, blur_radius=28, offset_y=5, alpha=160)

        mode_box = QGroupBox(f"☁️ Kết Nối Google Colab / Kaggle GPU Cloud ({self.workflow_name})")
        apply_elevated_shadow(mode_box, blur_radius=30, offset_y=6, alpha=170)
        self.grp_colab_box = mode_box
        mode_box_layout = QVBoxLayout(mode_box)
        mode_box_layout.setContentsMargins(10, 8, 10, 8)
        mode_box_layout.setSpacing(6)

        colab_row = QHBoxLayout()
        colab_row.setSpacing(8)
        lbl_url = QLabel("🌐 Cloud URL:")
        lbl_url.setStyleSheet("font-weight: 700; font-size: 12px;")
        colab_row.addWidget(lbl_url)

        self.txt_colab_url = QLineEdit()
        self.txt_colab_url.setPlaceholderText("Dán link Cloudflare Tunnel (https://xxxx-xxxx.trycloudflare.com)")
        self.txt_colab_url.setText(self.colab_url)
        self.txt_colab_url.returnPressed.connect(self.connect_colab)
        colab_row.addWidget(self.txt_colab_url, stretch=1)

        self.btn_colab_connect = QPushButton("🔗 Kết nối GPU")
        self.btn_colab_connect.setProperty("class", "btnConnect")
        self.btn_colab_connect.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_colab_connect.clicked.connect(self.connect_colab)
        colab_row.addWidget(self.btn_colab_connect)

        self.lbl_colab_badge = QLabel("● Chưa kết nối Colab")
        self.set_colab_badge_status("disconnected")
        colab_row.addWidget(self.lbl_colab_badge)

        base_batch = get_colab_batch_size()
        self.btn_colab_copy_top = QPushButton("📋 Copy Colab")
        self.btn_colab_copy_top.setProperty("class", "btnSecondary")
        self.btn_colab_copy_top.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_colab_copy_top.setToolTip(f"Sao chép nhanh mã nguồn VieNeu Google Colab (GPU Batch {base_batch} · tự chèn HF_TOKEN từ Settings)")
        self.btn_colab_copy_top.clicked.connect(self.quick_copy_colab_code)
        colab_row.addWidget(self.btn_colab_copy_top)

        self.btn_kaggle_copy_top = QPushButton("📋 Copy Kaggle")
        self.btn_kaggle_copy_top.setProperty("class", "btnSecondary")
        self.btn_kaggle_copy_top.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_kaggle_copy_top.setToolTip(f"Sao chép nhanh mã nguồn VieNeu Kaggle Dual-GPU T4 x2 (Batch {base_batch} · tự chèn HF_TOKEN từ Settings)")
        self.btn_kaggle_copy_top.clicked.connect(self.quick_copy_kaggle_code)
        colab_row.addWidget(self.btn_kaggle_copy_top)

        self.btn_open_web_top = QPushButton("⚡ Mở Colab")
        self.btn_open_web_top.setProperty("class", "btnSecondary")
        self.btn_open_web_top.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_open_web_top.clicked.connect(self.open_colab_web)
        colab_row.addWidget(self.btn_open_web_top)

        mode_box_layout.addLayout(colab_row)
        main_layout.addWidget(mode_box)

        self.tabs = QTabWidget()
        self.tabs.tabBar().hide()
        main_layout.addWidget(self.tabs, stretch=1)

        self._cached_voice_names = self._scan_voices_on_disk()

        self.create_voice_clone_tab()
        self._built_tabs.add(0)
        self.tabs.addTab(QWidget(), "Voice SRT")
        self.tabs.addTab(QWidget(), "Multi-speaker")
        self.tabs.addTab(QWidget(), "Multi-speaker-Studio")
        self.refresh_created_voices(use_cached=True)

        status_box = QGroupBox("📡 Status && Telemetry Logs")
        apply_elevated_shadow(status_box, blur_radius=30, offset_y=6, alpha=175)
        status_layout = QVBoxLayout(status_box)
        status_layout.setContentsMargins(10, 8, 10, 8)
        status_layout.setSpacing(6)

        self.log_console = QPlainTextEdit()
        self.log_console.setObjectName("telemetryConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMinimumHeight(54)
        self.log_console.setMaximumHeight(82)
        status_layout.addWidget(self.log_console)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        self.lbl_overall = QLabel("Overall: Idle")
        self.lbl_overall.setStyleSheet("font-weight: 600; font-size: 11.5px;")
        self.progress_overall = QProgressBar()
        self.progress_overall.setTextVisible(False)
        self.lbl_overall_val = QLabel("0%")
        self.lbl_overall_val.setProperty("pill", "true")

        self.lbl_elapsed = QLabel("Elapsed: 00:00")
        self.lbl_elapsed.setProperty("pill", "true")

        grid.addWidget(self.lbl_overall, 0, 0)
        grid.addWidget(self.progress_overall, 0, 1)
        grid.addWidget(self.lbl_overall_val, 0, 2)
        grid.addWidget(self.lbl_elapsed, 0, 3)
        grid.setColumnStretch(1, 1)

        status_layout.addLayout(grid)
        main_layout.addWidget(status_box)

    def set_workflow_name(self, name: str):
        self.workflow_name = name
        self.lbl_wf_tag.setText(f"<b>SESSION:</b> {name}")
        self.grp_colab_box.setTitle(f"☁️ Kết Nối Google Colab / Kaggle GPU Cloud ({name})")

    def quick_copy_colab_code(self):
        script_code = inject_hf_token_into_script(load_colab_run_script() or COLAB_RUN_SCRIPT)
        batch_val = get_colab_batch_size()
        tok_note = " · kèm HF_TOKEN" if get_saved_hf_token() else ""
        QApplication.clipboard().setText(script_code.strip())
        if hasattr(self, 'btn_colab_copy_top'):
            self.btn_colab_copy_top.setText('✅ Đã Copy Colab!')
            self.btn_colab_copy_top.setStyleSheet('background: #059669; color: #ffffff; font-weight: bold;')
            QTimer.singleShot(2500, self._restore_copy_button)
        self.log(f'📋 [CLIPBOARD] Đã sao chép mã nguồn VieNeu Google Colab (Batch {batch_val}{tok_note}) vào bộ nhớ tạm!')

    def _restore_copy_button(self):
        if hasattr(self, 'btn_colab_copy_top'):
            self.btn_colab_copy_top.setText('📋 Copy Colab')
            self.btn_colab_copy_top.setStyleSheet('')

    def quick_copy_kaggle_code(self):
        script_code = inject_hf_token_into_script(load_kaggle_run_script() or KAGGLE_RUN_SCRIPT)
        batch_val = get_colab_batch_size()
        tok_note = " · kèm HF_TOKEN" if get_saved_hf_token() else ""
        QApplication.clipboard().setText(script_code.strip())
        if hasattr(self, 'btn_kaggle_copy_top'):
            self.btn_kaggle_copy_top.setText('✅ Đã Copy Kaggle!')
            self.btn_kaggle_copy_top.setStyleSheet('background: #059669; color: #ffffff; font-weight: bold;')
            QTimer.singleShot(2500, self._restore_kaggle_copy_button)
        self.log(f'📋 [CLIPBOARD] Đã sao chép mã nguồn VieNeu Kaggle Dual-GPU T4 x2 (Batch {batch_val}{tok_note}) vào bộ nhớ tạm!')

    def _restore_kaggle_copy_button(self):
        if hasattr(self, 'btn_kaggle_copy_top'):
            self.btn_kaggle_copy_top.setText('📋 Copy Kaggle')
            self.btn_kaggle_copy_top.setStyleSheet('')

    def show_about_dialog(self):
        dialog = AboutDialog(self)
        dialog.exec()

    def open_colab_web(self):
        QDesktopServices.openUrl(QUrl("https://colab.research.google.com/"))

    def log(self, msg: str):
        timestamp = time.strftime("[%Y-%m-%d %H:%M:%S]")
        self.log_console.appendPlainText(f"{timestamp} {msg.strip()}")
        scrollbar = self.log_console.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _apply_wf_tag_style(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_wf_tag"):
            self.lbl_wf_tag.setStyleSheet(f"""
                QLabel {{
                    color: {t['accent_text']};
                    font-size: 11px;
                    font-weight: 700;
                    background-color: {t['accent_bg']};
                    border: 1px solid {t['accent_border']};
                    border-radius: 6px;
                    padding: 4px 10px;
                }}
            """)

    def refresh_theme_styles(self):
        self._apply_wf_tag_style()
        self.set_colab_badge_status(getattr(self, "_colab_badge_status", "disconnected"), getattr(self, "_colab_badge_detail", ""))
        if 3 in self._built_tabs and hasattr(self, "refresh_studio_theme_styles"):
            self.refresh_studio_theme_styles()
        if 2 in self._built_tabs and hasattr(self, "refresh_podcast_theme_styles"):
            self.refresh_podcast_theme_styles()

    def set_colab_badge_status(self, status, detail=""):
        self._colab_badge_status = status
        self._colab_badge_detail = detail
        if status == "connected":
            gpu_str = f" · {detail}" if detail else ""
            self.lbl_colab_badge.setText(f"● Đã kết nối VieNeu GPU · Sẵn sàng{gpu_str}")
            self.lbl_colab_badge.setStyleSheet(get_status_badge_stylesheet("connected"))
            self.status_updated.emit(self.workflow_id, "connected", detail)
        elif status == "connecting":
            self.lbl_colab_badge.setText("● Đang kết nối VieNeu GPU...")
            self.lbl_colab_badge.setStyleSheet(get_status_badge_stylesheet("connecting"))
            self.status_updated.emit(self.workflow_id, "connecting", "")
        elif status == "error":
            err_msg = f": {detail}" if detail else ""
            self.lbl_colab_badge.setText(f"● Lỗi kết nối Colab{err_msg}")
            self.lbl_colab_badge.setStyleSheet(get_status_badge_stylesheet("error"))
            self.status_updated.emit(self.workflow_id, "error", detail)
        else:
            self.lbl_colab_badge.setText("● Chưa kết nối Colab")
            self.lbl_colab_badge.setStyleSheet(get_status_badge_stylesheet("disconnected"))
            self.status_updated.emit(self.workflow_id, "disconnected", "")

    def connect_colab(self, silent=False):
        url = self.txt_colab_url.text().strip()
        if not url:
            if not silent:
                QMessageBox.warning(self, "Cảnh báo", "Vui lòng nhập đường link Cloudflare do Google Colab / Kaggle in ra!")
            return

        self.colab_url = url
        self.colab_client.set_base_url(url)
        self.set_colab_badge_status("connecting")
        self.btn_colab_connect.setEnabled(False)
        self.log(f"Đang kiểm tra kết nối tới VieNeu Server: {self.colab_client.base_url}")

        self.ping_worker = ColabPingWorker(self.colab_client)
        self.ping_worker.finished.connect(lambda ok, info, err: self.on_colab_ping_finished(ok, info, err, silent))
        self.ping_worker.start()

    def on_colab_ping_finished(self, success, info, error_msg, silent=False):
        self.btn_colab_connect.setEnabled(True)
        if success:
            gpu_info = info.get("gpu_info", info.get("gpu", "GPU sẵn sàng"))
            srv_ver = info.get("server_version", "")
            model_name = info.get("model_id", info.get("engine", "VieNeu-TTS v3 Turbo"))
            preset_voices = info.get("preset_voices", [])
            eff_batch = self.colab_client.get_effective_batch_size()
            if preset_voices:
                set_server_preset_voices(preset_voices)
                self.refresh_created_voices(use_cached=False)
            self.log(
                f"Kết nối GPU thành công: {gpu_info} | Model: {model_name} | Adaptive Batch: {eff_batch}"
                + (f" | {len(preset_voices)} giọng Preset" if preset_voices else "")
                + (f" [{srv_ver}]" if srv_ver else "")
            )
            if srv_ver != EXPECTED_SERVER_VERSION:
                self.log(
                    f"⚠️ Lưu ý quan trọng: Server đang chạy phiên bản khác ({srv_ver or 'không rõ'}). "
                    f"Hãy bấm 'Copy Colab' hoặc 'Copy Kaggle' và chạy lại cell Server để dùng đúng phiên bản VieNeu-TTS v3 Turbo Enhanced ({EXPECTED_SERVER_VERSION})!"
                )
            self.set_colab_badge_status("connected", gpu_info)
        else:
            self.log(f"Lỗi kết nối Colab: {error_msg}")
            self.set_colab_badge_status("error", "Kiểm tra link")
            if not silent:
                QMessageBox.critical(
                    self,
                    "Lỗi kết nối",
                    f"Không thể kết nối tới Server GPU tại:\n{self.colab_client.base_url}\n\n"
                    f"Chi tiết lỗi:\n{error_msg}\n\n"
                    "Vui lòng kiểm tra xem bạn đã chạy xong cell trên Google Colab / Kaggle và copy đúng link trycloudflare.com chưa."
                )

    def ensure_tab_built(self, index: int):
        if index in self._built_tabs or index not in (1, 2, 3) or self._building_tab:
            return
        self._building_tab = True
        was_init = getattr(self, "_is_initializing", False)
        self._is_initializing = True
        try:
            prev_idx = self.tabs.currentIndex()
            if index == 1:
                self.create_voice_srt_tab()
            elif index == 2:
                self.create_multi_speaker_tab()
            elif index == 3:
                self.create_multi_speaker_studio_tab()

            new_pos = self.tabs.count() - 1
            if new_pos > index:
                built_widget = self.tabs.widget(new_pos)
                built_title = self.tabs.tabText(new_pos)
                self.tabs.removeTab(new_pos)
                old_placeholder = self.tabs.widget(index)
                self.tabs.removeTab(index)
                self.tabs.insertTab(index, built_widget, built_title)
                if old_placeholder is not None:
                    old_placeholder.deleteLater()
            self._built_tabs.add(index)
            self.tabs.setCurrentIndex(prev_idx)

            self.refresh_created_voices(use_cached=True)
            out_txt = self.txt_output_wav.text().strip() if hasattr(self, "txt_output_wav") else self.default_output_dir
            temp_v = self.slider_temp.value() if hasattr(self, "slider_temp") else 80
            speed_v = self.slider_speed.value() if hasattr(self, "slider_speed") else 100
            top_p_v = self.slider_top_p.value() if hasattr(self, "slider_top_p") else 95
            top_k_v = self.slider_top_k.value() if hasattr(self, "slider_top_k") else 25
            rep_v = self.slider_rep_penalty.value() if hasattr(self, "slider_rep_penalty") else 120
            ref_codes_v = self.chk_use_ref_codes.isChecked() if hasattr(self, "chk_use_ref_codes") else True

            if index == 1:
                self.txt_srt_output_wav.setText(out_txt)
                self.slider_srt_temp.setValue(temp_v)
                self.lbl_srt_temp.setText(f"{temp_v / 100:.2f}")
                self.slider_srt_speed.setValue(speed_v)
                self.lbl_srt_speed.setText(f"{speed_v / 100:.2f}")
                self.slider_srt_top_p.setValue(top_p_v)
                self.lbl_srt_top_p.setText(f"{top_p_v / 100:.2f}")
                self.slider_srt_top_k.setValue(top_k_v)
                self.lbl_srt_top_k.setText(str(top_k_v))
                self.slider_srt_rep_penalty.setValue(rep_v)
                self.lbl_srt_rep_penalty.setText(f"{rep_v / 100:.2f}")
                self.chk_srt_use_ref_codes.setChecked(ref_codes_v)
            elif index == 2:
                self.txt_multi_output_wav.setText(out_txt)
                self.slider_multi_temp.setValue(temp_v)
                self.lbl_multi_temp.setText(f"{temp_v / 100:.2f}")
                self.slider_multi_speed.setValue(speed_v)
                self.lbl_multi_speed.setText(f"{speed_v / 100:.2f}")
                self.slider_multi_top_p.setValue(top_p_v)
                self.lbl_multi_top_p.setText(f"{top_p_v / 100:.2f}")
                self.slider_multi_top_k.setValue(top_k_v)
                self.lbl_multi_top_k.setText(str(top_k_v))
                self.slider_multi_rep_penalty.setValue(rep_v)
                self.lbl_multi_rep_penalty.setText(f"{rep_v / 100:.2f}")
                self.chk_multi_use_ref_codes.setChecked(ref_codes_v)
            elif index == 3:
                self.txt_studio_output_wav.setText(out_txt)

            if self._pending_tab_data:
                self._apply_pending_tab_data(index, self._pending_tab_data)
        finally:
            self._building_tab = False
            self._is_initializing = was_init

    @staticmethod
    def _match_voice_in_combo(combo, raw_voice: str):
        if not combo or not raw_voice:
            return
        idx = combo.findText(raw_voice)
        if idx < 0 and is_preset_voice(raw_voice):
            idx = combo.findText(format_preset_display_name(raw_voice))
        if idx >= 0:
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def _apply_pending_tab_data(self, index: int, data: dict):
        if not data:
            return
        if index == 1:
            if data.get("voice_name"):
                self._match_voice_in_combo(self.cb_srt_created_voice, str(data["voice_name"]).strip())
            if "srt_split" in data:
                is_split = bool(data["srt_split"])
                self.chk_srt_split.setChecked(is_split)
                self.chk_srt_merge.setChecked(not is_split)
            elif "srt_merge" in data:
                is_merge = bool(data["srt_merge"])
                self.chk_srt_merge.setChecked(is_merge)
                self.chk_srt_split.setChecked(not is_merge)
            if "srt_naming" in data:
                try:
                    self.cb_srt_naming.setCurrentIndex(int(data["srt_naming"]))
                except Exception:
                    pass
        elif index == 2:
            if data.get("speaker_1_voice"):
                self._match_voice_in_combo(self.cb_multi_speaker_1, str(data["speaker_1_voice"]).strip())
            if data.get("speaker_2_voice"):
                self._match_voice_in_combo(self.cb_multi_speaker_2, str(data["speaker_2_voice"]).strip())
            if data.get("multi_text"):
                self.txt_multi_content.setPlainText(str(data["multi_text"]))
            if "speaker_pause" in data:
                try:
                    self.slider_multi_pause.setValue(int(round(float(data["speaker_pause"]) * 10)))
                except Exception:
                    pass
            if "multi_split" in data:
                is_split = bool(data["multi_split"])
                self.chk_multi_split.setChecked(is_split)
                self.chk_multi_merge.setChecked(not is_split)
            elif "multi_merge" in data:
                is_merge = bool(data["multi_merge"])
                self.chk_multi_merge.setChecked(is_merge)
                self.chk_multi_split.setChecked(not is_merge)
            if "multi_naming" in data:
                try:
                    self.cb_multi_naming.setCurrentIndex(int(data["multi_naming"]))
                except Exception:
                    pass
        elif index == 3:
            self.txt_studio_script.clear()
            if isinstance(data.get("studio_roster"), list) and data["studio_roster"]:
                self.table_studio_roster.setRowCount(0)
                for char in data["studio_roster"]:
                    v_str = str(char.get("voice", "")).strip()
                    if v_str and is_preset_voice(v_str):
                        v_str = format_preset_display_name(v_str)
                    self.add_studio_roster_row(
                        char_id=char.get("id"),
                        name=char.get("name", ""),
                        voice=v_str,
                        speed=char.get("speed", 1.0),
                        instruct=char.get("instruct", ""),
                        save_config=False,
                    )
                self.table_studio_roster.scrollToTop()
            self.update_studio_stats()
            if "studio_naming" in data:
                try:
                    self.cb_studio_naming.setCurrentIndex(int(data["studio_naming"]))
                except Exception:
                    pass
            if "studio_merge" in data:
                self.chk_studio_merge.setChecked(bool(data["studio_merge"]))
            if "studio_pause" in data:
                try:
                    self.spin_studio_pause.setValue(float(data["studio_pause"]))
                except Exception:
                    pass

    def switch_tab(self, index):
        if (hasattr(self, 'synth_worker') and self.synth_worker.isRunning()) or \
           (hasattr(self, 'srt_worker') and self.srt_worker.isRunning()) or \
           (hasattr(self, 'multi_worker') and self.multi_worker.isRunning()) or \
           (hasattr(self, 'studio_worker') and self.studio_worker and self.studio_worker.isRunning()) or \
           getattr(self, 'is_queue_running', False) or \
           getattr(self, 'is_srt_queue_running', False) or \
           getattr(self, 'is_multi_queue_running', False):
            return
        self.ensure_tab_built(index)
        self.tabs.setCurrentIndex(index)
        self.btn_tab_clone.setChecked(index == 0)
        self.btn_tab_srt.setChecked(index == 1)
        self.btn_tab_multi.setChecked(index == 2)
        if hasattr(self, 'btn_tab_studio'):
            self.btn_tab_studio.setChecked(index == 3)

    def open_create_voice_modal(self):
        w = self.window()
        if w and hasattr(w, "open_create_voice_dialog"):
            w.open_create_voice_dialog()

    def open_voice_library_modal(self, target_combo=None):
        w = self.window()
        if w and hasattr(w, "open_voice_library_dialog"):
            w.open_voice_library_dialog(target_combobox=target_combo)

    def apply_voice_from_library(self, voice_name: str):
        if not voice_name:
            return
        resolved = format_preset_display_name(voice_name) if is_preset_voice(voice_name) else voice_name
        self.saved_voice_name = resolved
        self.refresh_created_voices(newly_created_voice=resolved)
        if hasattr(self, 'cb_created_voice'):
            self.cb_created_voice.setCurrentText(resolved)
        if 1 in self._built_tabs and hasattr(self, 'cb_srt_created_voice'):
            self.cb_srt_created_voice.setCurrentText(resolved)
        self.save_parent_workflows()

    def _scan_voices_on_disk(self) -> list:
        voices_dir = os.path.join("user_data", "vieneu", "voices")
        os.makedirs(voices_dir, exist_ok=True)
        pt_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
        try:
            pt_files.sort(key=lambda f: os.path.getmtime(os.path.join(voices_dir, f)), reverse=True)
        except Exception:
            pass
        custom_voices = [os.path.splitext(f)[0] for f in pt_files]
        return get_combined_voice_choices(custom_voices)

    def refresh_created_voices(self, newly_created_voice="", use_cached: bool = False):
        if isinstance(newly_created_voice, bool):
            newly_created_voice = ""
        if use_cached and getattr(self, "_cached_voice_names", None) is not None:
            voices = list(self._cached_voice_names)
        else:
            voices = self._scan_voices_on_disk()
            self._cached_voice_names = list(voices)

        if newly_created_voice and not is_preset_voice(newly_created_voice) and newly_created_voice in voices:
            voices.remove(newly_created_voice)
            voices.insert(0, newly_created_voice)

        def _populate_combo(combo, preferred, fallback_idx=0):
            if not combo:
                return
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(voices)
            target = preferred
            if target and target not in voices and is_preset_voice(target):
                target = format_preset_display_name(target)
            if target in voices:
                combo.setCurrentText(target)
            elif voices:
                combo.setCurrentIndex(min(fallback_idx, len(voices) - 1))
            combo.blockSignals(False)

        cur_cv = (self.cb_created_voice.currentText() if hasattr(self, 'cb_created_voice') else "") or self.saved_voice_name
        _populate_combo(getattr(self, 'cb_created_voice', None), newly_created_voice or cur_cv, 0)

        if 1 in self._built_tabs:
            cur_srt = (self.cb_srt_created_voice.currentText() if hasattr(self, 'cb_srt_created_voice') else "") or self.saved_voice_name
            _populate_combo(getattr(self, 'cb_srt_created_voice', None), newly_created_voice or cur_srt, 0)

        if 2 in self._built_tabs:
            cur_spk1 = (self.cb_multi_speaker_1.currentText() if hasattr(self, 'cb_multi_speaker_1') else "") or self.saved_speaker_1
            cur_spk2 = (self.cb_multi_speaker_2.currentText() if hasattr(self, 'cb_multi_speaker_2') else "") or self.saved_speaker_2
            _populate_combo(getattr(self, 'cb_multi_speaker_1', None), cur_spk1, 0)
            _populate_combo(getattr(self, 'cb_multi_speaker_2', None), cur_spk2, 1 if len(voices) > 1 else 0)

        if hasattr(self, 'cross_lingual_widget'):
            self.cross_lingual_widget.refresh_source_voices(newly_created_voice=newly_created_voice)

        if 3 in self._built_tabs and hasattr(self, 'refresh_studio_roster_voices'):
            self.refresh_studio_roster_voices(voices)

    def browse_output(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất âm thanh", self.txt_output_wav.text())
        if dir_path:
            self.txt_output_wav.setText(dir_path)
            if 1 in self._built_tabs and hasattr(self, 'txt_srt_output_wav'):
                self.txt_srt_output_wav.setText(dir_path)
            if 2 in self._built_tabs and hasattr(self, 'txt_multi_output_wav'):
                self.txt_multi_output_wav.setText(dir_path)
            if 3 in self._built_tabs and hasattr(self, 'txt_studio_output_wav'):
                self.txt_studio_output_wav.setText(dir_path)
            self.save_parent_workflows()

    def browse_ref_audio(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Chọn file âm thanh mẫu", "", "Audio Files (*.wav *.mp3 *.flac *.ogg *.m4a)")
        if file_path:
            self.txt_ref_audio.setText(file_path)

    def open_output_folder(self):
        folder = self.txt_output_wav.text()
        if os.path.exists(folder):
            os.startfile(folder)
        else:
            QMessageBox.warning(self, "Warning", "Thư mục output chưa tồn tại.")

    def open_last_output(self):
        if self.last_output_path and os.path.exists(self.last_output_path):
            os.startfile(self.last_output_path)
        else:
            QMessageBox.warning(self, "Warning", "Chưa có file output nào được tạo trong session này.")

    def update_char_count(self):
        cnt = len(self.txt_synth_text.toPlainText())
        self.lbl_char_count.setText(f"Character: {cnt:,}")

    def set_controls_enabled(self, enabled: bool):
        for attr in ('btn_tab_clone', 'btn_tab_srt', 'btn_tab_multi', 'btn_tab_studio'):
            if hasattr(self, attr):
                getattr(self, attr).setEnabled(enabled)

        if hasattr(self, 'txt_synth_text'):
            self.txt_synth_text.setReadOnly(not enabled)
        for attr in (
            'cb_created_voice', 'btn_refresh_voice', 'btn_add_voice_quick',
            'txt_instruct', 'txt_output_wav', 'btn_output_browse',
            'grp_gen_settings', 'grp_clone_export_opts', 'btn_generate',
            'txt_colab_url', 'btn_colab_connect',
        ):
            if hasattr(self, attr):
                getattr(self, attr).setEnabled(enabled)

        for attr in (
            'btn_start_queue', 'btn_add_queue_files', 'btn_add_queue_folder',
            'btn_remove_queue_selected', 'btn_clear_queue',
        ):
            if hasattr(self, attr):
                getattr(self, attr).setEnabled(enabled and not getattr(self, 'is_queue_running', False))

        if 1 in self._built_tabs:
            if hasattr(self, 'txt_srt_content'):
                self.txt_srt_content.setReadOnly(not enabled)
            for attr in (
                'btn_browse_srt', 'cb_srt_created_voice', 'btn_srt_refresh_voice',
                'txt_srt_output_wav', 'btn_srt_output_browse', 'grp_srt_settings',
                'grp_srt_export_opts', 'btn_srt_generate',
            ):
                if hasattr(self, attr):
                    getattr(self, attr).setEnabled(enabled)
            for attr in (
                'btn_start_srt_queue', 'btn_add_srt_queue_files', 'btn_add_srt_queue_folder',
                'btn_remove_srt_queue_selected', 'btn_clear_srt_queue',
            ):
                if hasattr(self, attr):
                    getattr(self, attr).setEnabled(enabled and not getattr(self, 'is_srt_queue_running', False))

        if 2 in self._built_tabs:
            if hasattr(self, 'txt_multi_content'):
                self.txt_multi_content.setReadOnly(not enabled)
            for attr in (
                'cb_multi_speaker_1', 'cb_multi_speaker_2', 'btn_multi_refresh_voice',
                'txt_multi_output_wav', 'btn_multi_output_browse', 'grp_multi_settings',
                'grp_multi_export_opts', 'btn_multi_generate', 'btn_insert_spk1', 'btn_insert_spk2',
            ):
                if hasattr(self, attr):
                    getattr(self, attr).setEnabled(enabled)
            for attr in (
                'btn_start_multi_queue', 'btn_add_multi_queue_files', 'btn_add_multi_queue_folder',
                'btn_remove_multi_queue_selected', 'btn_clear_multi_queue',
            ):
                if hasattr(self, attr):
                    getattr(self, attr).setEnabled(enabled and not getattr(self, 'is_multi_queue_running', False))

        if 3 in self._built_tabs:
            if hasattr(self, 'txt_studio_script'):
                self.txt_studio_script.setReadOnly(not enabled)
            for attr in (
                'table_studio_roster', 'btn_studio_add_char', 'btn_studio_auto_detect',
                'btn_studio_sync_speed', 'btn_studio_open_lib', 'btn_studio_reset_chars',
                'btn_studio_refresh_voices', 'cb_studio_naming', 'chk_studio_merge',
                'spin_studio_pause', 'txt_studio_output_wav', 'btn_studio_output_browse',
                'btn_studio_generate',
            ):
                if hasattr(self, attr):
                    getattr(self, attr).setEnabled(enabled)

        if enabled:
            for attr in ('btn_stop', 'btn_stop_queue'):
                if hasattr(self, attr):
                    getattr(self, attr).setEnabled(False)
            if 1 in self._built_tabs:
                for attr in ('btn_srt_stop', 'btn_stop_srt_queue'):
                    if hasattr(self, attr):
                        getattr(self, attr).setEnabled(False)
            if 2 in self._built_tabs:
                for attr in ('btn_multi_stop', 'btn_stop_multi_queue'):
                    if hasattr(self, attr):
                        getattr(self, attr).setEnabled(False)
            if 3 in self._built_tabs and hasattr(self, 'btn_studio_stop'):
                self.btn_studio_stop.setEnabled(False)

    def update_elapsed(self):
        if self.start_time:
            elapsed = int(time.time() - self.start_time)
            mins, secs = divmod(elapsed, 60)
            self.lbl_elapsed.setText(f"Elapsed: {mins:02d}:{secs:02d}")

    def update_fake_progress(self):
        if self.fake_progress_val < 95:
            increment = max(1, (95 - self.fake_progress_val) // 10)
            self.fake_progress_val += increment
            self.progress_overall.setValue(self.fake_progress_val)
            self.lbl_overall_val.setText(f"{self.fake_progress_val}%")

    def on_synth_progress(self, percent, phase, status_msg):
        self.lbl_overall.setText(f"Overall: {status_msg}")
        self.progress_overall.setValue(percent)
        self.lbl_overall_val.setText(f"{percent}%")
        self.status_updated.emit(self.workflow_id, "running", f"{percent}%")

    def on_synth_finished(self, waveform, sr, error):
        self.elapsed_timer.stop()
        self.set_controls_enabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_overall.setValue(100)
        self.lbl_overall_val.setText("100%")
        self.lbl_overall.setText("Overall: Idle")
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if error:
            if error != "Stopped by user":
                self.log(f"Lỗi tạo giọng: {error}")
                self.status_updated.emit(self.workflow_id, "error", str(error))
                QMessageBox.critical(self.window(), f"❌ Thất Bại · {self.workflow_name}", f"[{self.workflow_name}] Gặp lỗi khi tạo giọng:\n{error}")
        else:
            gen_files = getattr(self.synth_worker, "generated_files", []) if hasattr(self, "synth_worker") else []
            qa_warnings = getattr(self.synth_worker, "qa_warnings", []) if hasattr(self, "synth_worker") else []
            qa_summary_note = ""
            if qa_warnings:
                warn_items_str = ", ".join(
                    f"#{w['seq']} ({','.join(w.get('reasons', [])[:2])})"
                    for w in qa_warnings[:10]
                )
                if len(qa_warnings) > 10:
                    warn_items_str += f", ... (+{len(qa_warnings) - 10} câu)"
                self.log(f"⚠️ [Auto-QA] Còn {len(qa_warnings)} câu chưa đạt tuyệt đối (nên nghe kiểm tra lại): {warn_items_str}")
                qa_summary_note = f"\n\n⚠️ Auto-QA gợi ý nghe lại {len(qa_warnings)} câu:\n{warn_items_str}"
            elif gen_files and (hasattr(self, "chk_auto_qa") and self.chk_auto_qa.isChecked()):
                self.log(f"🛡️ [Auto-QA] 100% ({len(gen_files)}/{len(gen_files)}) câu đã vượt qua kiểm duyệt sạch!")
            out_folder = self.txt_output_wav.text().strip() or self.default_output_dir
            try:
                os.makedirs(out_folder, exist_ok=True)
                out_file = ""
                if len(waveform) > 0:
                    out_file = os.path.join(out_folder, f"clone_{int(time.time())}.wav")
                    sf.write(out_file, waveform, sr)
                    self.last_output_path = out_file
                elif gen_files:
                    self.last_output_path = gen_files[0]

                if gen_files and out_file:
                    self.log(f"✅ Tạo giọng thành công! Đã tách {len(gen_files)} file lẻ và lưu file tổng: {out_file}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files + Master")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã xuất thành công {len(gen_files)} file voice tách lẻ và 1 file tổng Master!\n\n"
                        f"📁 File Master:\n{out_file}{qa_summary_note}"
                    )
                elif gen_files:
                    self.log(f"✅ Tách lẻ giọng thành công ({len(gen_files)} files) tại: {out_folder}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tách lẻ thành công {len(gen_files)} file voice riêng biệt!\n\n"
                        f"📁 Thư mục lưu:\n{out_folder}{qa_summary_note}"
                    )
                elif out_file:
                    self.log(f"✅ Tạo giọng thành công! Đã lưu: {out_file}")
                    self.status_updated.emit(self.workflow_id, "done", os.path.basename(out_file))
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tạo âm thanh thành công!\n\n"
                        f"📁 File đã lưu tại:\n{out_file}"
                    )
            except Exception as e:
                self.log(f"Lỗi lưu file: {e}")
                QMessageBox.critical(self.window(), f"❌ Lỗi Lưu File · {self.workflow_name}", f"[{self.workflow_name}] Lỗi lưu file:\n{e}")

    def to_dict(self):
        pending = getattr(self, "_pending_tab_data", {}) or {}
        voice_val = ""
        if hasattr(self, 'cb_created_voice') and self.cb_created_voice.count() > 0:
            voice_val = self.cb_created_voice.currentText().strip()
        elif self.saved_voice_name:
            voice_val = self.saved_voice_name

        if 2 in self._built_tabs:
            spk1_val = self.cb_multi_speaker_1.currentText().strip() if self.cb_multi_speaker_1.count() > 0 else self.saved_speaker_1
            spk2_val = self.cb_multi_speaker_2.currentText().strip() if self.cb_multi_speaker_2.count() > 0 else self.saved_speaker_2
            multi_text_val = self.txt_multi_content.toPlainText()
            pause_val = round(self.slider_multi_pause.value() / 10.0, 2)
            multi_merge_val = self.chk_multi_merge.isChecked()
            multi_split_val = self.chk_multi_split.isChecked()
            multi_naming_val = self.cb_multi_naming.currentIndex()
        else:
            voices = getattr(self, "_cached_voice_names", []) or []
            spk1_val = self.saved_speaker_1 or pending.get("speaker_1_voice", voices[0] if voices else "")
            spk2_val = self.saved_speaker_2 or pending.get("speaker_2_voice", voices[1] if len(voices) > 1 else spk1_val)
            multi_text_val = str(pending.get("multi_text", ""))
            pause_val = float(pending.get("speaker_pause", 0.4))
            multi_split_val = bool(pending.get("multi_split", False))
            multi_merge_val = not multi_split_val if "multi_split" in pending else bool(pending.get("multi_merge", True))
            multi_naming_val = int(pending.get("multi_naming", 0))

        if 3 in self._built_tabs:
            studio_roster_val = self.get_studio_roster_data()
            studio_naming_val = self.cb_studio_naming.currentIndex()
            studio_merge_val = self.chk_studio_merge.isChecked()
            studio_pause_val = float(self.spin_studio_pause.value())
        else:
            studio_roster_val = pending.get("studio_roster", [])
            studio_naming_val = int(pending.get("studio_naming", 0))
            studio_merge_val = bool(pending.get("studio_merge", True))
            studio_pause_val = float(pending.get("studio_pause", 0.40))

        clone_merge_val = self.chk_clone_merge.isChecked() if hasattr(self, 'chk_clone_merge') else True
        clone_split_val = self.chk_clone_split.isChecked() if hasattr(self, 'chk_clone_split') else False
        clone_split_mode_val = (
            self.cb_clone_split_mode.currentData()
            if (hasattr(self, 'cb_clone_split_mode') and self.cb_clone_split_mode.currentData() in ("sentence", "line"))
            else "sentence"
        )
        clone_naming_val = self.cb_clone_naming.currentIndex() if hasattr(self, 'cb_clone_naming') else 0

        if 1 in self._built_tabs:
            srt_merge_val = self.chk_srt_merge.isChecked()
            srt_split_val = self.chk_srt_split.isChecked()
            srt_naming_val = self.cb_srt_naming.currentIndex()
        else:
            srt_split_val = bool(pending.get("srt_split", False))
            srt_merge_val = not srt_split_val if "srt_split" in pending else bool(pending.get("srt_merge", True))
            srt_naming_val = int(pending.get("srt_naming", 0))

        return {
            "id": self.workflow_id,
            "name": self.workflow_name,
            "voice_name": voice_val,
            "speaker_1_voice": spk1_val,
            "speaker_2_voice": spk2_val,
            "multi_text": multi_text_val,
            "speaker_pause": pause_val,
            "clone_merge": clone_merge_val,
            "clone_split": clone_split_val,
            "clone_split_mode": clone_split_mode_val,
            "clone_naming": clone_naming_val,
            "srt_merge": srt_merge_val,
            "srt_split": srt_split_val,
            "srt_naming": srt_naming_val,
            "multi_merge": multi_merge_val,
            "multi_split": multi_split_val,
            "multi_naming": multi_naming_val,
            "studio_script": "",
            "studio_roster": studio_roster_val,
            "studio_naming": studio_naming_val,
            "studio_merge": studio_merge_val,
            "studio_pause": studio_pause_val,
            "output_dir": self.txt_output_wav.text().strip(),
            "temperature": round(self.slider_temp.value() / 100.0, 2) if hasattr(self, "slider_temp") else 0.80,
            "top_p": round(self.slider_top_p.value() / 100.0, 2) if hasattr(self, "slider_top_p") else 0.95,
            "top_k": int(self.slider_top_k.value()) if hasattr(self, "slider_top_k") else 25,
            "repetition_penalty": round(self.slider_rep_penalty.value() / 100.0, 2) if hasattr(self, "slider_rep_penalty") else 1.20,
            "use_ref_codes": self.chk_use_ref_codes.isChecked() if hasattr(self, "chk_use_ref_codes") else True,
            "speed": round(self.slider_speed.value() / 100.0, 2),
            "auto_qa": self.chk_auto_qa.isChecked() if hasattr(self, "chk_auto_qa") else True,
            "script_queue": [],
            "srt_queue": [],
            "multi_queue": [],
        }

    def from_dict(self, data: dict):
        if not data:
            return
        self._pending_tab_data = dict(data)
        if data.get("voice_name"):
            raw_v = str(data["voice_name"]).strip()
            self.saved_voice_name = format_preset_display_name(raw_v) if is_preset_voice(raw_v) else raw_v
            if hasattr(self, "cb_created_voice"):
                self._match_voice_in_combo(self.cb_created_voice, self.saved_voice_name)

        if data.get("speaker_1_voice"):
            raw_s1 = str(data["speaker_1_voice"]).strip()
            self.saved_speaker_1 = format_preset_display_name(raw_s1) if is_preset_voice(raw_s1) else raw_s1

        if data.get("speaker_2_voice"):
            raw_s2 = str(data["speaker_2_voice"]).strip()
            self.saved_speaker_2 = format_preset_display_name(raw_s2) if is_preset_voice(raw_s2) else raw_s2

        if "clone_split" in data and hasattr(self, "chk_clone_split"):
            is_split = bool(data["clone_split"])
            self.chk_clone_split.setChecked(is_split)
            if hasattr(self, "chk_clone_merge"):
                self.chk_clone_merge.setChecked(not is_split)
        elif "clone_merge" in data and hasattr(self, "chk_clone_merge"):
            is_merge = bool(data["clone_merge"])
            self.chk_clone_merge.setChecked(is_merge)
            if hasattr(self, "chk_clone_split"):
                self.chk_clone_split.setChecked(not is_merge)
        if "clone_split_mode" in data and hasattr(self, "cb_clone_split_mode"):
            try:
                mode_idx = self.cb_clone_split_mode.findData(str(data["clone_split_mode"]))
                if mode_idx >= 0:
                    self.cb_clone_split_mode.setCurrentIndex(mode_idx)
            except Exception:
                pass
        if "clone_naming" in data and hasattr(self, "cb_clone_naming"):
            try:
                self.cb_clone_naming.setCurrentIndex(int(data["clone_naming"]))
            except Exception:
                pass

        if data.get("output_dir"):
            self.txt_output_wav.setText(data["output_dir"])

        if "temperature" in data and hasattr(self, "slider_temp"):
            try:
                tv = float(data["temperature"])
                self.slider_temp.setValue(int(round(tv * 100)) if tv <= 2.5 else int(round(tv)))
            except Exception:
                pass
        if "top_p" in data and hasattr(self, "slider_top_p"):
            try:
                pv = float(data["top_p"])
                self.slider_top_p.setValue(int(round(pv * 100)) if pv <= 1.5 else int(round(pv)))
            except Exception:
                pass
        if "top_k" in data and hasattr(self, "slider_top_k"):
            try:
                self.slider_top_k.setValue(int(data["top_k"]))
            except Exception:
                pass
        if "repetition_penalty" in data and hasattr(self, "slider_rep_penalty"):
            try:
                rv = float(data["repetition_penalty"])
                self.slider_rep_penalty.setValue(int(round(rv * 100)) if rv <= 3.0 else int(round(rv)))
            except Exception:
                pass
        self._sync_prosody_preset_combo()
        if "use_ref_codes" in data and hasattr(self, "chk_use_ref_codes"):
            self.chk_use_ref_codes.setChecked(bool(data["use_ref_codes"]))
        if "speed" in data:
            try:
                s_val = float(data["speed"])
                slider_val = int(round(s_val * 100)) if s_val <= 10 else int(round(s_val))
                self.slider_speed.setValue(slider_val)
            except Exception:
                pass
        if "auto_qa" in data and hasattr(self, "chk_auto_qa"):
            try:
                self.chk_auto_qa.setChecked(bool(data["auto_qa"]))
            except Exception:
                pass

        for built_idx in list(self._built_tabs):
            if built_idx in (1, 2, 3):
                self._apply_pending_tab_data(built_idx, data)

        self.chk_denoise.setChecked(True)
        self.chk_preprocess.setChecked(True)
        self.chk_postprocess.setChecked(True)
        if hasattr(self, "chk_srt_denoise"):
            self.chk_srt_denoise.setChecked(True)
        if hasattr(self, "chk_srt_preprocess"):
            self.chk_srt_preprocess.setChecked(True)
        if hasattr(self, "chk_srt_postprocess"):
            self.chk_srt_postprocess.setChecked(True)

        # Reset trường dữ liệu phiên làm việc về trống khi mở app
        self.txt_colab_url.clear()
        self.colab_url = ""
        self.colab_client.set_base_url("")
        self.set_colab_badge_status("disconnected")
        self.txt_synth_text.clear()
        self.txt_instruct.clear()
        if hasattr(self, "txt_srt_content"):
            self.txt_srt_content.clear()
        if hasattr(self, "txt_studio_script"):
            self.txt_studio_script.clear()
        if hasattr(self, "update_studio_stats"):
            self.update_studio_stats()
        self.update_char_count()
