"""
Multi-Speaker Podcast Tab Mixin (2-speaker Dialogue Synthesis 48kHz) for VieNeu-TTS v3 Turbo
"""
import os
import time
import soundfile as sf

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QLineEdit, QTextEdit, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QFileDialog, QMessageBox, QGroupBox,
    QSplitter, QSlider, QComboBox, QCheckBox, QFormLayout, QFrame,
    QSizePolicy
)

from vieneu_studio.workers import MultiSpeakerSynthesisWorker
from vieneu_studio.models.config import VieNeuGenerationConfig
from vieneu_studio.utils.colab_client import DEFAULT_SAMPLE_RATE
from vieneu_studio.utils.voice_utils import is_preset_voice, make_preset_prompt_ref
from vieneu_studio.gui.styles import apply_elevated_shadow, apply_neon_button_glow, get_theme_tokens


class PodcastTabMixin:
    """Mixin containing all UI building and logic for Multi-speaker Podcast Tab."""

    def create_multi_speaker_tab(self):
        tab = QWidget()
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        tab_layout.setSpacing(0)

        self.podcast_splitter = QSplitter(Qt.Horizontal)
        self.podcast_splitter.setHandleWidth(6)
        self.podcast_splitter.setChildrenCollapsible(False)

        # =====================================================================
        # LEFT PANE: Dialogue Script, Speaker Voices, Export Mode & Action Bar
        # =====================================================================
        left_widget = QWidget()
        left_col = QVBoxLayout(left_widget)
        left_col.setContentsMargins(4, 4, 6, 4)
        left_col.setSpacing(8)

        pod_editor_card = QFrame()
        pod_editor_card.setObjectName("editorCard")
        apply_elevated_shadow(pod_editor_card, blur_radius=32, offset_y=7, alpha=170)
        pod_editor_layout = QVBoxLayout(pod_editor_card)
        pod_editor_layout.setContentsMargins(12, 10, 12, 10)
        pod_editor_layout.setSpacing(8)

        script_header = QHBoxLayout()
        lbl_script = QLabel("👥 Kịch Bản Hội Thoại Multi-speaker (Podcast 2 Người)")
        lbl_script.setStyleSheet("font-weight: 700; font-size: 13px;")
        script_header.addWidget(lbl_script)
        script_header.addStretch()

        self.btn_insert_spk1 = QPushButton("➕ [Speaker 1]")
        self.btn_insert_spk1.setProperty("class", "btnSecondary")
        self.btn_insert_spk1.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_insert_spk1.clicked.connect(lambda: self.insert_speaker_tag(1))
        script_header.addWidget(self.btn_insert_spk1)

        self.btn_insert_spk2 = QPushButton("➕ [Speaker 2]")
        self.btn_insert_spk2.setProperty("class", "btnSecondary")
        self.btn_insert_spk2.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_insert_spk2.clicked.connect(lambda: self.insert_speaker_tag(2))
        script_header.addWidget(self.btn_insert_spk2)

        pod_editor_layout.addLayout(script_header)

        self.txt_multi_content = QTextEdit()
        self.txt_multi_content.setPlaceholderText(
            "Nhập kịch bản hội thoại Podcast giữa 2 người nói...\n\n"
            "Ví dụ:\n"
            "[Speaker 1] Xin chào quý vị khán giả, chào mừng đến với bản tin thể thao hôm nay.\n"
            "[Speaker 2] Chào anh! Rất vui được cùng phân tích trận derby kịch tính vừa qua [cười].\n"
            "[Speaker 1] Ngay bây giờ chúng ta sẽ điểm lại những diễn biến nóng nhất."
        )
        self.txt_multi_content.textChanged.connect(self.update_multi_stats)
        pod_editor_layout.addWidget(self.txt_multi_content, stretch=1)

        stats_layout = QHBoxLayout()
        self.lbl_multi_stats = QLabel("Ký tự: 0 | Đoạn thoại: 0 (Spk 1: 0, Spk 2: 0)")
        self.lbl_multi_stats.setStyleSheet("font-size: 11.5px; font-weight: 600;")
        stats_layout.addWidget(self.lbl_multi_stats)
        stats_layout.addStretch()
        pod_editor_layout.addLayout(stats_layout)
        left_col.addWidget(pod_editor_card, stretch=1)

        # 4. Speaker Voice Selection Group
        spk_box = QGroupBox("🎙️ Chọn Giọng Đọc Cho Từng Người Nói (Preset / Clone)")
        apply_elevated_shadow(spk_box, blur_radius=30, offset_y=6, alpha=165)
        spk_layout = QHBoxLayout(spk_box)
        spk_layout.setContentsMargins(10, 8, 10, 8)
        spk_layout.setSpacing(10)

        spk1_vbox = QVBoxLayout()
        lbl_spk1 = QLabel("Giọng Speaker 1:")
        lbl_spk1.setStyleSheet("font-weight: 700;")
        self.cb_multi_speaker_1 = QComboBox()
        self.cb_multi_speaker_1.activated.connect(self.on_multi_spk1_selected)
        spk1_vbox.addWidget(lbl_spk1)
        spk1_vbox.addWidget(self.cb_multi_speaker_1)
        spk_layout.addLayout(spk1_vbox, stretch=1)

        spk2_vbox = QVBoxLayout()
        lbl_spk2 = QLabel("Giọng Speaker 2:")
        lbl_spk2.setStyleSheet("font-weight: 700;")
        self.cb_multi_speaker_2 = QComboBox()
        self.cb_multi_speaker_2.activated.connect(self.on_multi_spk2_selected)
        spk2_vbox.addWidget(lbl_spk2)
        spk2_vbox.addWidget(self.cb_multi_speaker_2)
        spk_layout.addLayout(spk2_vbox, stretch=1)

        ref_vbox = QVBoxLayout()
        lbl_ref_spacer = QLabel(" ")
        lbl_ref_spacer.setStyleSheet("font-size: 11px;")
        self.btn_multi_refresh_voice = QPushButton("🔄 Tải lại")
        self.btn_multi_refresh_voice.setToolTip("Làm mới danh sách giọng Preset & voice Clone (.pt)")
        self.btn_multi_refresh_voice.setProperty("class", "btnSecondary")
        self.btn_multi_refresh_voice.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_multi_refresh_voice.clicked.connect(self.refresh_created_voices)
        ref_vbox.addWidget(lbl_ref_spacer)
        ref_vbox.addWidget(self.btn_multi_refresh_voice)
        spk_layout.addLayout(ref_vbox)

        lib_vbox = QVBoxLayout()
        lbl_lib_spacer = QLabel(" ")
        lbl_lib_spacer.setStyleSheet("font-size: 11px;")
        self.btn_multi_open_lib = QPushButton("🎧 Thư Viện")
        self.btn_multi_open_lib.setToolTip("Mở Thư Viện Giọng Nói để xem trực quan và nghe thử trước khi chọn giọng")
        self.btn_multi_open_lib.setProperty("class", "btnSecondary")
        self.btn_multi_open_lib.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_multi_open_lib.clicked.connect(lambda: self.open_voice_library_modal())
        lib_vbox.addWidget(lbl_lib_spacer)
        lib_vbox.addWidget(self.btn_multi_open_lib)
        spk_layout.addLayout(lib_vbox)

        left_col.addWidget(spk_box)

        # 5. Output Mode & Naming Options (1-of-2 Mutually Exclusive)
        multi_opt_box = QGroupBox("⚙️ Tùy Chọn Xuất Audio Hội Thoại (Ghép Tổng / Tách Lẻ File Voice)")
        apply_elevated_shadow(multi_opt_box, blur_radius=30, offset_y=6, alpha=165)
        self.grp_multi_export_opts = multi_opt_box
        multi_opt_layout = QVBoxLayout(multi_opt_box)
        multi_opt_layout.setContentsMargins(10, 6, 10, 8)
        multi_opt_layout.setSpacing(8)

        multi_chk_row = QHBoxLayout()
        multi_chk_row.setSpacing(14)
        self.chk_multi_merge = QCheckBox("Ghép 1 file tổng (Master)")
        self.chk_multi_merge.setToolTip("Ghép 1 file tổng (Full Podcast Master)")
        self.chk_multi_merge.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_multi_merge.setChecked(True)
        self.chk_multi_split = QCheckBox("Tách lẻ từng lượt (CapCut)")
        self.chk_multi_split.setToolTip("Tách lẻ từng lượt thoại (CapCut / Premiere)")
        self.chk_multi_split.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_multi_split.setChecked(False)
        self.chk_multi_merge.toggled.connect(self._on_multi_merge_toggled)
        self.chk_multi_split.toggled.connect(self._on_multi_split_toggled)
        multi_chk_row.addWidget(self.chk_multi_merge)
        multi_chk_row.addWidget(self.chk_multi_split)
        multi_chk_row.addStretch()
        multi_opt_layout.addLayout(multi_chk_row)

        multi_naming_row = QHBoxLayout()
        lbl_multi_naming = QLabel("Quy tắc đặt tên file lẻ:")
        lbl_multi_naming.setStyleSheet("font-weight: bold; font-size: 12px;")
        multi_naming_row.addWidget(lbl_multi_naming)
        self.cb_multi_naming = QComboBox()
        self.cb_multi_naming.addItem("[Tên Giọng]_[Lượt].wav (vd: Minh_Duc_1.wav, Mai_Anh_1.wav)")
        self.cb_multi_naming.addItem("[STT Tổng]_[Tên Giọng]_[Lượt].wav (vd: 001_Minh_Duc_1.wav)")
        self.cb_multi_naming.setEnabled(False)
        self.cb_multi_naming.currentIndexChanged.connect(lambda _: self.save_parent_workflows())
        multi_naming_row.addWidget(self.cb_multi_naming, stretch=1)
        multi_opt_layout.addLayout(multi_naming_row)

        output_layout = QHBoxLayout()
        output_layout.setSpacing(6)
        out_lbl = QLabel("Thư mục xuất:")
        out_lbl.setMinimumWidth(100)
        out_lbl.setStyleSheet("font-weight: 700;")
        output_layout.addWidget(out_lbl)
        self.txt_multi_output_wav = QLineEdit()
        self.txt_multi_output_wav.setText(self.default_output_dir)
        self.txt_multi_output_wav.editingFinished.connect(self.on_multi_output_dir_edited)
        output_layout.addWidget(self.txt_multi_output_wav, stretch=1)

        btn_output_browse = QPushButton("📁 Chọn...")
        btn_output_browse.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_multi_output_browse = btn_output_browse
        btn_output_browse.clicked.connect(self.browse_multi_output)
        output_layout.addWidget(btn_output_browse)
        multi_opt_layout.addLayout(output_layout)

        left_col.addWidget(multi_opt_box)

        # 6. Action Buttons
        btn_action_layout = QHBoxLayout()
        btn_action_layout.setSpacing(8)
        self.btn_multi_open_folder = QPushButton("📂 Mở Thư Mục")
        self.btn_multi_open_folder.setProperty("class", "btnSecondary")
        self.btn_multi_open_folder.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_multi_open_folder.clicked.connect(self.open_multi_output_folder)

        self.btn_multi_open_last = QPushButton("🔊 Nghe File Cuối")
        self.btn_multi_open_last.setProperty("class", "btnSecondary")
        self.btn_multi_open_last.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_multi_open_last.clicked.connect(self.open_multi_last_output)

        self.btn_multi_generate = QPushButton("✨ Generate Multi-speaker")
        self.btn_multi_generate.setProperty("class", "btnPrimaryAction")
        self.btn_multi_generate.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_multi_generate.clicked.connect(self.generate_multi_speaker)
        apply_neon_button_glow(self.btn_multi_generate)

        self.btn_multi_stop = QPushButton("⏹️ Stop")
        self.btn_multi_stop.setProperty("class", "btnDanger")
        self.btn_multi_stop.setMinimumWidth(90)
        self.btn_multi_stop.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_multi_stop.clicked.connect(self.stop_multi_speaker_synth)
        self.btn_multi_stop.setEnabled(False)

        btn_action_layout.addWidget(self.btn_multi_open_folder)
        btn_action_layout.addWidget(self.btn_multi_open_last)
        btn_action_layout.addWidget(self.btn_multi_generate, stretch=2)
        btn_action_layout.addWidget(self.btn_multi_stop)
        left_col.addLayout(btn_action_layout)

        self.podcast_splitter.addWidget(left_widget)

        # =====================================================================
        # RIGHT PANE: Multi-speaker Generation Settings & Batch Queue
        # =====================================================================
        right_widget = QWidget()
        right_col = QVBoxLayout(right_widget)
        right_col.setContentsMargins(6, 4, 4, 4)
        right_col.setSpacing(8)

        gen_box = QGroupBox("🎛️ Multi-speaker VieNeu Sampling Settings")
        apply_elevated_shadow(gen_box, blur_radius=32, offset_y=7, alpha=170)
        self.grp_multi_settings = gen_box
        gen_main_layout = QVBoxLayout(gen_box)
        gen_main_layout.setContentsMargins(10, 8, 10, 8)
        gen_main_layout.setSpacing(6)

        top_row1 = QHBoxLayout()
        top_row1.setSpacing(8)

        self.lbl_multi_lang_hdr = QLabel("Language:")
        self.lbl_multi_lang_hdr.setStyleSheet(f"font-weight: 700; color: {get_theme_tokens()['accent_text']}; font-size: 11px;")
        top_row1.addWidget(self.lbl_multi_lang_hdr)

        self.cb_multi_lang = QComboBox()
        self.cb_multi_lang.addItems(["Vietnamese", "English", "Auto"])
        self.cb_multi_lang.setCurrentText("Vietnamese")
        self.cb_multi_lang.setMinimumWidth(85)
        self.cb_multi_lang.setStyleSheet("""
            QComboBox {
                font-weight: 600;
                font-size: 11px;
                padding: 3px 8px;
                min-width: 75px;
            }
        """)
        top_row1.addWidget(self.cb_multi_lang)

        self.lbl_multi_pause_hdr = QLabel("Pause:")
        self.lbl_multi_pause_hdr.setStyleSheet(f"font-weight: 700; color: {get_theme_tokens()['accent_text']}; font-size: 11px;")
        top_row1.addWidget(self.lbl_multi_pause_hdr)

        self.slider_multi_pause = QSlider(Qt.Horizontal)
        self.slider_multi_pause.setRange(0, 30)
        self.slider_multi_pause.setValue(4)
        self.lbl_multi_pause = QLabel("0.4s")
        self.lbl_multi_pause.setProperty("pill", "true")
        self.lbl_multi_pause.setAlignment(Qt.AlignCenter)
        self.lbl_multi_pause.setMinimumWidth(36)
        self.slider_multi_pause.valueChanged.connect(self.on_multi_pause_value_changed)
        self.slider_multi_pause.sliderReleased.connect(self.save_parent_workflows)
        top_row1.addWidget(self.slider_multi_pause)
        top_row1.addWidget(self.lbl_multi_pause)

        gen_main_layout.addLayout(top_row1)

        # 2x2 Grid so every sampling switch renders cleanly without truncation
        self.multi_switches_grid = QGridLayout()
        self.multi_switches_grid.setHorizontalSpacing(14)
        self.multi_switches_grid.setVerticalSpacing(6)
        self.chk_multi_use_ref_codes = QCheckBox("Use Ref Codes")
        self.chk_multi_use_ref_codes.setChecked(True)
        self.chk_multi_use_ref_codes.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_multi_use_ref_codes.toggled.connect(self.on_multi_use_ref_codes_toggled)
        self.chk_multi_denoise = QCheckBox("Denoise")
        self.chk_multi_denoise.setChecked(True)
        self.chk_multi_denoise.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_multi_preprocess = QCheckBox("Preprocess")
        self.chk_multi_preprocess.setChecked(True)
        self.chk_multi_preprocess.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_multi_postprocess = QCheckBox("Postprocess")
        self.chk_multi_postprocess.setChecked(True)
        self.chk_multi_postprocess.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)

        self.multi_switches_grid.addWidget(self.chk_multi_use_ref_codes, 0, 0)
        self.multi_switches_grid.addWidget(self.chk_multi_denoise, 0, 1)
        self.multi_switches_grid.addWidget(self.chk_multi_preprocess, 1, 0)
        self.multi_switches_grid.addWidget(self.chk_multi_postprocess, 1, 1)
        self.multi_switches_grid.setColumnStretch(0, 1)
        self.multi_switches_grid.setColumnStretch(1, 1)
        gen_main_layout.addLayout(self.multi_switches_grid)

        sliders_layout = QHBoxLayout()
        sliders_layout.setSpacing(12)

        col1_form = QFormLayout()
        col1_form.setVerticalSpacing(4)
        col1_form.setHorizontalSpacing(6)
        col1_form.setContentsMargins(0, 0, 0, 0)

        self.slider_multi_temp = QSlider(Qt.Horizontal)
        self.slider_multi_temp.setRange(10, 150)
        self.slider_multi_temp.setValue(80)
        self.lbl_multi_temp = QLabel("0.80")
        self.lbl_multi_temp.setProperty("pill", "true")
        self.lbl_multi_temp.setAlignment(Qt.AlignCenter)
        self.lbl_multi_temp.setMinimumWidth(40)
        self.slider_multi_temp.valueChanged.connect(self.on_multi_temp_value_changed)
        self.slider_multi_temp.sliderReleased.connect(self.save_parent_workflows)
        h_temp = QHBoxLayout()
        h_temp.addWidget(self.slider_multi_temp)
        h_temp.addWidget(self.lbl_multi_temp)
        col1_form.addRow("Temp", h_temp)

        self.slider_multi_speed = QSlider(Qt.Horizontal)
        self.slider_multi_speed.setRange(50, 150)
        self.slider_multi_speed.setValue(100)
        self.lbl_multi_speed = QLabel("1.00")
        self.lbl_multi_speed.setProperty("pill", "true")
        self.lbl_multi_speed.setAlignment(Qt.AlignCenter)
        self.lbl_multi_speed.setMinimumWidth(40)
        self.slider_multi_speed.valueChanged.connect(self.on_multi_speed_value_changed)
        self.slider_multi_speed.sliderReleased.connect(self.save_parent_workflows)
        h_speed = QHBoxLayout()
        h_speed.addWidget(self.slider_multi_speed)
        h_speed.addWidget(self.lbl_multi_speed)
        col1_form.addRow("Speed", h_speed)

        self.slider_multi_top_p = QSlider(Qt.Horizontal)
        self.slider_multi_top_p.setRange(10, 100)
        self.slider_multi_top_p.setValue(95)
        self.lbl_multi_top_p = QLabel("0.95")
        self.lbl_multi_top_p.setProperty("pill", "true")
        self.lbl_multi_top_p.setAlignment(Qt.AlignCenter)
        self.lbl_multi_top_p.setMinimumWidth(40)
        self.slider_multi_top_p.valueChanged.connect(self.on_multi_top_p_value_changed)
        self.slider_multi_top_p.sliderReleased.connect(self.save_parent_workflows)
        h_topp = QHBoxLayout()
        h_topp.addWidget(self.slider_multi_top_p)
        h_topp.addWidget(self.lbl_multi_top_p)
        col1_form.addRow("Top-P", h_topp)

        sliders_layout.addLayout(col1_form, stretch=1)

        col2_form = QFormLayout()
        col2_form.setVerticalSpacing(4)
        col2_form.setHorizontalSpacing(6)
        col2_form.setContentsMargins(0, 0, 0, 0)

        self.slider_multi_top_k = QSlider(Qt.Horizontal)
        self.slider_multi_top_k.setRange(1, 100)
        self.slider_multi_top_k.setValue(25)
        self.lbl_multi_top_k = QLabel("25")
        self.lbl_multi_top_k.setProperty("pill", "true")
        self.lbl_multi_top_k.setAlignment(Qt.AlignCenter)
        self.lbl_multi_top_k.setMinimumWidth(40)
        self.slider_multi_top_k.valueChanged.connect(self.on_multi_top_k_value_changed)
        self.slider_multi_top_k.sliderReleased.connect(self.save_parent_workflows)
        h_topk = QHBoxLayout()
        h_topk.addWidget(self.slider_multi_top_k)
        h_topk.addWidget(self.lbl_multi_top_k)
        col2_form.addRow("Top-K", h_topk)

        self.slider_multi_rep_penalty = QSlider(Qt.Horizontal)
        self.slider_multi_rep_penalty.setRange(100, 200)
        self.slider_multi_rep_penalty.setValue(120)
        self.lbl_multi_rep_penalty = QLabel("1.20")
        self.lbl_multi_rep_penalty.setProperty("pill", "true")
        self.lbl_multi_rep_penalty.setAlignment(Qt.AlignCenter)
        self.lbl_multi_rep_penalty.setMinimumWidth(40)
        self.slider_multi_rep_penalty.valueChanged.connect(self.on_multi_rep_penalty_value_changed)
        self.slider_multi_rep_penalty.sliderReleased.connect(self.save_parent_workflows)
        h_rep = QHBoxLayout()
        h_rep.addWidget(self.slider_multi_rep_penalty)
        h_rep.addWidget(self.lbl_multi_rep_penalty)
        col2_form.addRow("Rep Pen", h_rep)

        sliders_layout.addLayout(col2_form, stretch=1)
        gen_main_layout.addLayout(sliders_layout)

        right_col.addWidget(gen_box)

        # 2. Batch Script Queue Box (.txt)
        multi_queue_box = QGroupBox("📋 Hàng Chờ Kịch Bản Hội Thoại (.txt)")
        apply_elevated_shadow(multi_queue_box, blur_radius=32, offset_y=7, alpha=170)
        self.grp_multi_batch_queue = multi_queue_box
        multi_queue_layout = QVBoxLayout(multi_queue_box)
        multi_queue_layout.setContentsMargins(10, 10, 10, 10)
        multi_queue_layout.setSpacing(6)

        multi_btn_bar = QHBoxLayout()
        multi_btn_bar.setSpacing(6)

        self.btn_add_multi_queue_files = QPushButton("➕ Thêm File (.txt)")
        self.btn_add_multi_queue_files.setProperty("class", "btnSecondary")
        self.btn_add_multi_queue_files.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_add_multi_queue_files.setToolTip("Chọn 1 hoặc nhiều file kịch bản hội thoại .txt")
        self.btn_add_multi_queue_files.clicked.connect(self.add_multi_queue_files)
        multi_btn_bar.addWidget(self.btn_add_multi_queue_files)

        self.btn_add_multi_queue_folder = QPushButton("📁 Thêm Thư Mục")
        self.btn_add_multi_queue_folder.setProperty("class", "btnSecondary")
        self.btn_add_multi_queue_folder.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_add_multi_queue_folder.setToolTip("Quét tất cả file .txt trong một thư mục")
        self.btn_add_multi_queue_folder.clicked.connect(self.add_multi_queue_folder)
        multi_btn_bar.addWidget(self.btn_add_multi_queue_folder)

        self.btn_remove_multi_queue_selected = QPushButton("🗑️ Xóa")
        self.btn_remove_multi_queue_selected.setProperty("class", "btnSecondary")
        self.btn_remove_multi_queue_selected.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_remove_multi_queue_selected.setToolTip("Xóa các kịch bản đang chọn khỏi hàng chờ")
        self.btn_remove_multi_queue_selected.clicked.connect(self.remove_multi_queue_selected)
        multi_btn_bar.addWidget(self.btn_remove_multi_queue_selected)

        self.btn_clear_multi_queue = QPushButton("🧹 Xóa Hết")
        self.btn_clear_multi_queue.setProperty("class", "btnSecondary")
        self.btn_clear_multi_queue.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_clear_multi_queue.setToolTip("Làm sạch toàn bộ hàng chờ kịch bản hội thoại")
        self.btn_clear_multi_queue.clicked.connect(self.clear_multi_queue)
        multi_btn_bar.addWidget(self.btn_clear_multi_queue)

        multi_queue_layout.addLayout(multi_btn_bar)

        self.tbl_multi_queue = QTableWidget(0, 4)
        self.tbl_multi_queue.setHorizontalHeaderLabels(["#", "Tên Kịch Bản Podcast", "Ký tự", "Trạng thái"])
        self.tbl_multi_queue.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_multi_queue.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tbl_multi_queue.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_multi_queue.verticalHeader().setVisible(False)
        self.tbl_multi_queue.setShowGrid(False)
        self.tbl_multi_queue.setAlternatingRowColors(True)
        self.tbl_multi_queue.horizontalHeader().setStretchLastSection(True)
        self.tbl_multi_queue.setColumnWidth(0, 36)
        self.tbl_multi_queue.setColumnWidth(1, 210)
        self.tbl_multi_queue.setColumnWidth(2, 65)
        self.tbl_multi_queue.itemDoubleClicked.connect(self.on_multi_queue_item_double_clicked)
        multi_queue_layout.addWidget(self.tbl_multi_queue, stretch=1)

        multi_ctrl_frame = QFrame()
        multi_ctrl_bar = QHBoxLayout(multi_ctrl_frame)
        multi_ctrl_bar.setContentsMargins(4, 4, 4, 4)
        multi_ctrl_bar.setSpacing(10)

        self.lbl_multi_queue_status = QLabel("Hàng chờ: 0 kịch bản")
        self.lbl_multi_queue_status.setStyleSheet("font-size: 11.5px; font-weight: 700;")
        multi_ctrl_bar.addWidget(self.lbl_multi_queue_status, stretch=1)

        self.btn_start_multi_queue = QPushButton("▶️ Chạy Hàng Chờ")
        self.btn_start_multi_queue.setProperty("class", "btnPrimaryAction")
        self.btn_start_multi_queue.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_start_multi_queue.setToolTip("Xử lý lần lượt từng kịch bản podcast trong hàng chờ")
        self.btn_start_multi_queue.clicked.connect(self.start_multi_queue)
        multi_ctrl_bar.addWidget(self.btn_start_multi_queue)

        self.btn_stop_multi_queue = QPushButton("⏹️ Dừng Hàng Chờ")
        self.btn_stop_multi_queue.setProperty("class", "btnDanger")
        self.btn_stop_multi_queue.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_stop_multi_queue.setEnabled(False)
        self.btn_stop_multi_queue.setToolTip("Dừng quá trình xử lý hàng chờ podcast")
        self.btn_stop_multi_queue.clicked.connect(self.stop_multi_queue)
        multi_ctrl_bar.addWidget(self.btn_stop_multi_queue)

        multi_queue_layout.addWidget(multi_ctrl_frame)

        right_col.addWidget(multi_queue_box, stretch=1)
        self.podcast_splitter.addWidget(right_widget)
        self.podcast_splitter.setSizes([640, 480])

        tab_layout.addWidget(self.podcast_splitter)
        self.tabs.addTab(tab, "Multi-speaker")

    def refresh_podcast_theme_styles(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_multi_lang_hdr"):
            self.lbl_multi_lang_hdr.setStyleSheet(f"font-weight: 700; color: {t['accent_text']}; font-size: 11px;")
        if hasattr(self, "lbl_multi_pause_hdr"):
            self.lbl_multi_pause_hdr.setStyleSheet(f"font-weight: 700; color: {t['accent_text']}; font-size: 11px;")

    def _on_multi_merge_toggled(self, checked: bool):
        if hasattr(self, 'chk_multi_split'):
            self.chk_multi_split.blockSignals(True)
            self.chk_multi_split.setChecked(not checked)
            self.chk_multi_split.blockSignals(False)
        if hasattr(self, 'cb_multi_naming') and hasattr(self, 'chk_multi_split'):
            self.cb_multi_naming.setEnabled(self.chk_multi_split.isChecked())
        self.save_parent_workflows()

    def _on_multi_split_toggled(self, checked: bool):
        if hasattr(self, 'chk_multi_merge'):
            self.chk_multi_merge.blockSignals(True)
            self.chk_multi_merge.setChecked(not checked)
            self.chk_multi_merge.blockSignals(False)
        if hasattr(self, 'cb_multi_naming'):
            self.cb_multi_naming.setEnabled(checked)
        self.save_parent_workflows()

    def insert_speaker_tag(self, spk_num: int):
        cursor = self.txt_multi_content.textCursor()
        tag = f"\n[Speaker {spk_num}] " if cursor.position() > 0 else f"[Speaker {spk_num}] "
        cursor.insertText(tag)
        self.txt_multi_content.setTextCursor(cursor)
        self.txt_multi_content.setFocus()

    def update_multi_stats(self):
        text = self.txt_multi_content.toPlainText()
        chars = len(text)
        segments = MultiSpeakerSynthesisWorker.parse_dialogue(text)
        spk1_count = sum(1 for s in segments if s['speaker'] == 1)
        spk2_count = sum(1 for s in segments if s['speaker'] == 2)
        self.lbl_multi_stats.setText(f"Ký tự: {chars} | Đoạn thoại: {len(segments)} (Spk 1: {spk1_count}, Spk 2: {spk2_count})")

    def browse_multi_output(self):
        base_dir = self.txt_multi_output_wav.text() if hasattr(self, 'txt_multi_output_wav') else self.txt_output_wav.text()
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất âm thanh Podcast", base_dir)
        if dir_path:
            if hasattr(self, 'txt_multi_output_wav'):
                self.txt_multi_output_wav.setText(dir_path)
            if hasattr(self, 'txt_output_wav'):
                self.txt_output_wav.setText(dir_path)
            if hasattr(self, 'txt_srt_output_wav'):
                self.txt_srt_output_wav.setText(dir_path)
            self.save_parent_workflows()

    def open_multi_output_folder(self):
        folder = self.txt_multi_output_wav.text() if hasattr(self, 'txt_multi_output_wav') else self.txt_output_wav.text()
        if os.path.exists(folder):
            os.startfile(folder)
        else:
            QMessageBox.information(self, "Thông báo", f"Thư mục không tồn tại: {folder}")

    def open_multi_last_output(self):
        last_file = getattr(self, 'last_multi_output_path', None) or getattr(self, 'last_output_path', None)
        if last_file and os.path.exists(last_file):
            os.startfile(last_file)
        else:
            QMessageBox.information(self, "Thông báo", "Chưa có file âm thanh Multi-speaker nào được tạo trong phiên này.")

    def _resolve_multi_voices(self):
        voices_dir = os.path.join("user_data", "vieneu", "voices")
        spk1_name = self.cb_multi_speaker_1.currentText().strip()
        spk2_name = self.cb_multi_speaker_2.currentText().strip()

        def _one(v_name):
            if is_preset_voice(v_name):
                return make_preset_prompt_ref(v_name), True
            p = os.path.join(voices_dir, f"{v_name}.pt")
            return p, bool(v_name and os.path.exists(p))

        spk1_path, ok1 = _one(spk1_name)
        spk2_path, ok2 = _one(spk2_name)
        return spk1_name, spk1_path, ok1, spk2_name, spk2_path, ok2

    def _build_multi_synthesis_kwargs(self) -> dict:
        lang = self.cb_multi_lang.currentText()
        return {
            "language": "Vietnamese" if lang == "Auto" else lang,
            "denoise": self.chk_multi_denoise.isChecked(),
            "preprocess_prompt": self.chk_multi_preprocess.isChecked(),
            "postprocess_output": self.chk_multi_postprocess.isChecked(),
            "generation_config": VieNeuGenerationConfig(
                temperature=round(self.slider_multi_temp.value() / 100.0, 2),
                top_p=round(self.slider_multi_top_p.value() / 100.0, 2),
                top_k=int(self.slider_multi_top_k.value()),
                repetition_penalty=round(self.slider_multi_rep_penalty.value() / 100.0, 2),
                use_ref_codes=self.chk_multi_use_ref_codes.isChecked() if hasattr(self, "chk_multi_use_ref_codes") else True,
                denoise=self.chk_multi_denoise.isChecked(),
                preprocess_prompt=self.chk_multi_preprocess.isChecked(),
                postprocess_output=self.chk_multi_postprocess.isChecked(),
            ),
            "speed": self.slider_multi_speed.value() / 100.0,
        }

    def generate_multi_speaker(self):
        text = self.txt_multi_content.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Warning", "Vui lòng nhập nội dung kịch bản hội thoại.")
            return

        spk1_name, spk1_path, ok1, spk2_name, spk2_path, ok2 = self._resolve_multi_voices()
        if not ok1:
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng cho Speaker 1: '{spk1_name}'.")
            return
        if not ok2:
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng cho Speaker 2: '{spk2_name}'.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối GPU' cho {self.workflow_name} trước khi tạo Multi-speaker audio.")
            return

        pause_sec = self.slider_multi_pause.value() / 10.0
        kwargs = self._build_multi_synthesis_kwargs()

        self.set_controls_enabled(False)
        self.btn_multi_stop.setEnabled(True)

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        self.lbl_overall.setText("Overall: Generating Multi-speaker Podcast (VieNeu GPU 48kHz)...")
        self.progress_overall.setValue(0)
        self.lbl_overall_val.setText("0%")
        self.status_updated.emit(self.workflow_id, "running", "Generating Multi-speaker...")

        split_files = self.chk_multi_split.isChecked() if hasattr(self, 'chk_multi_split') else False
        merge_master = self.chk_multi_merge.isChecked() if hasattr(self, 'chk_multi_merge') else True
        naming_fmt = (
            "seq_name_turn"
            if (hasattr(self, 'cb_multi_naming') and self.cb_multi_naming.currentIndex() == 1)
            else "name_turn"
        )
        out_dir = self.txt_multi_output_wav.text().strip() or self.txt_output_wav.text().strip() or self.default_output_dir

        self.multi_worker = MultiSpeakerSynthesisWorker(
            text=text,
            spk1_path=spk1_path,
            spk2_path=spk2_path,
            pause_duration=pause_sec,
            kwargs=kwargs,
            colab_client=self.colab_client,
            split_files=split_files,
            merge_master=merge_master,
            output_dir=out_dir,
            naming_format=naming_fmt,
            spk1_name=spk1_name,
            spk2_name=spk2_name,
        )
        self.multi_worker.progress.connect(self.on_synth_progress)
        self.multi_worker.segment_done.connect(
            lambda seq, fp: self.log(f"✅ [Multi-speaker] Đoạn {seq:02d} hoàn thành -> {os.path.basename(fp)}")
        )
        self.multi_worker.finished.connect(self.on_multi_synth_finished)
        self.multi_worker.start()

    def stop_multi_speaker_synth(self):
        if getattr(self, 'is_multi_queue_running', False):
            self.stop_multi_queue()
            return
        if hasattr(self, 'multi_worker') and self.multi_worker.isRunning():
            self.multi_worker.stop()
            self.log("🛑 Đang dừng tạo Multi-speaker...")
            self.btn_multi_stop.setEnabled(False)

    def on_multi_synth_finished(self, waveform, sampling_rate, error):
        self.elapsed_timer.stop()
        self.set_controls_enabled(True)
        self.btn_multi_stop.setEnabled(False)
        self.progress_overall.setValue(100)
        self.lbl_overall_val.setText("100%")
        self.lbl_overall.setText("Overall: Idle")
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if error:
            if error != "Stopped by user":
                self.log(f"Lỗi tạo Multi-speaker: {error}")
                self.status_updated.emit(self.workflow_id, "error", str(error))
                QMessageBox.critical(self.window(), f"❌ Thất Bại · {self.workflow_name}", f"[{self.workflow_name}] Lỗi tạo audio Multi-speaker:\n{error}")
        else:
            gen_files = getattr(self.multi_worker, "generated_files", []) if hasattr(self, "multi_worker") else []
            out_folder = self.txt_multi_output_wav.text().strip() or self.txt_output_wav.text().strip() or self.default_output_dir
            try:
                os.makedirs(out_folder, exist_ok=True)
                out_file = ""
                out_filename = ""
                if len(waveform) > 0:
                    out_filename = f"podcast_dialogue_{int(time.time())}.wav"
                    out_file = os.path.join(out_folder, out_filename)
                    sf.write(out_file, waveform, sampling_rate or DEFAULT_SAMPLE_RATE)
                    self.last_multi_output_path = out_file
                    self.last_output_path = out_file
                elif gen_files:
                    self.last_multi_output_path = gen_files[0]
                    self.last_output_path = gen_files[0]

                if gen_files and out_file:
                    self.log(f"🎉 Tạo Multi-speaker thành công! Đã tách {len(gen_files)} file lẻ và lưu file tổng: {out_file}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files + Master")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã xuất thành công {len(gen_files)} file thoại tách lẻ và 1 file tổng Podcast Master!\n\n"
                        f"📁 File Master:\n{out_file}"
                    )
                elif gen_files:
                    self.log(f"🎉 Tách lẻ Multi-speaker thành công ({len(gen_files)} files) tại: {out_folder}")
                    self.status_updated.emit(self.workflow_id, "done", f"{len(gen_files)} files")
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tách lẻ thành công {len(gen_files)} file thoại Speaker 1 & 2!\n\n"
                        f"📁 Thư mục lưu:\n{out_folder}"
                    )
                elif out_file:
                    self.log(f"🎉 Tạo Multi-speaker thành công! Đã lưu: {out_file}")
                    self.status_updated.emit(self.workflow_id, "done", out_filename)
                    QMessageBox.information(
                        self.window(),
                        f"🎉 Hoàn Thành · {self.workflow_name}",
                        f"[{self.workflow_name}] Đã tạo âm thanh hội thoại Podcast thành công!\n\n"
                        f"📁 File đã lưu tại:\n{out_file}"
                    )
            except Exception as e:
                self.log(f"Lỗi lưu file: {e}")
                QMessageBox.critical(self.window(), f"❌ Lỗi Lưu File · {self.workflow_name}", f"[{self.workflow_name}] Lỗi lưu file:\n{e}")

    def add_multi_queue_files(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn file kịch bản hội thoại .txt vào hàng chờ",
            "",
            "Text Files (*.txt);;All Files (*)"
        )
        if not file_paths:
            return
        self._append_to_multi_queue(file_paths)

    def add_multi_queue_folder(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa file kịch bản hội thoại .txt", "")
        if not dir_path:
            return
        txt_files = []
        for root, _, files in os.walk(dir_path):
            for f in sorted(files):
                if f.lower().endswith(".txt"):
                    txt_files.append(os.path.join(root, f))
        if not txt_files:
            QMessageBox.information(self, "Thông báo", "Không tìm thấy file .txt nào trong thư mục đã chọn.")
            return
        self._append_to_multi_queue(txt_files)

    def _append_to_multi_queue(self, file_paths):
        added = 0
        existing_paths = {item["file_path"] for item in self.multi_queue}
        for path in file_paths:
            if path in existing_paths:
                continue
            char_count = self._count_file_chars(path)
            self.multi_queue.append({
                "file_path": path,
                "filename": os.path.basename(path),
                "char_count": char_count,
                "status": "pending",
                "error_msg": "",
                "out_file": ""
            })
            existing_paths.add(path)
            added += 1

        self.refresh_multi_queue_table()
        if added > 0:
            self.log(f"📋 [Hàng Chờ Podcast] Đã thêm {added} file kịch bản hội thoại vào hàng chờ ({len(self.multi_queue)} tổng cộng).")
            self.save_parent_workflows()

    def remove_multi_queue_selected(self):
        selected_rows = sorted(set(idx.row() for idx in self.tbl_multi_queue.selectedIndexes()), reverse=True)
        if not selected_rows:
            return
        for r in selected_rows:
            if 0 <= r < len(self.multi_queue):
                if self.is_multi_queue_running and r == self.multi_queue_current_index:
                    QMessageBox.warning(self, "Cảnh báo", "Không thể xóa kịch bản đang được xử lý!")
                    continue
                del self.multi_queue[r]
        self.refresh_multi_queue_table()
        self.save_parent_workflows()

    def clear_multi_queue(self):
        if self.is_multi_queue_running:
            reply = QMessageBox.question(
                self,
                "Xác nhận",
                "Hàng chờ kịch bản hội thoại đang chạy. Bạn có chắc muốn dừng và xóa toàn bộ hàng chờ không?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
            self.stop_multi_queue()
        self.multi_queue.clear()
        self.refresh_multi_queue_table()
        self.save_parent_workflows()

    def on_multi_queue_item_double_clicked(self, item):
        row = item.row()
        if 0 <= row < len(self.multi_queue):
            file_path = self.multi_queue[row]["file_path"]
            if os.path.exists(file_path):
                text = self._read_file_text(file_path)
                if text:
                    self.txt_multi_content.setPlainText(text)
                    self.log(f"👁️ [Hàng Chờ Podcast] Đã nạp kịch bản '{os.path.basename(file_path)}' vào ô nhập hội thoại để xem nhanh.")

    def refresh_multi_queue_table(self):
        self.tbl_multi_queue.setRowCount(len(self.multi_queue))
        done_cnt = 0
        for i, item in enumerate(self.multi_queue):
            stt_item = QTableWidgetItem(str(i + 1))
            stt_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_multi_queue.setItem(i, 0, stt_item)

            fn_item = QTableWidgetItem(item["filename"])
            fn_item.setToolTip(item["file_path"])
            self.tbl_multi_queue.setItem(i, 1, fn_item)

            chars_str = f"{item['char_count']:,}" if item.get("char_count", 0) > 0 else "0"
            char_item = QTableWidgetItem(chars_str)
            char_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_multi_queue.setItem(i, 2, char_item)

            status = item.get("status", "pending")
            status_item = QTableWidgetItem()
            if status == "pending":
                status_item.setText("⏳ Chờ chạy")
                status_item.setForeground(QColor("#94a3b8"))
            elif status == "running":
                status_item.setText("🔄 Đang tạo...")
                status_item.setForeground(QColor("#38bdf8"))
            elif status == "done":
                done_cnt += 1
                status_item.setText("✅ Hoàn thành")
                status_item.setForeground(QColor("#10b981"))
                if item.get("out_file"):
                    status_item.setToolTip(f"Đã lưu tại: {item['out_file']}")
            elif status == "error":
                status_item.setText("❌ Lỗi")
                status_item.setForeground(QColor("#ef4444"))
                if item.get("error_msg"):
                    status_item.setToolTip(item["error_msg"])
            status_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_multi_queue.setItem(i, 3, status_item)

        total = len(self.multi_queue)
        if total == 0:
            self.lbl_multi_queue_status.setText("Hàng chờ: 0 kịch bản")
        else:
            self.lbl_multi_queue_status.setText(f"Tiến độ: {done_cnt}/{total} ({int(done_cnt / total * 100) if total else 0}%)")

    def start_multi_queue(self):
        if not self.multi_queue:
            QMessageBox.information(self, "Thông báo", "Hàng chờ kịch bản hội thoại đang rỗng! Vui lòng bấm '➕ Thêm File (.txt)' hoặc '📁 Thêm Thư Mục' để thêm file.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối GPU' cho {self.workflow_name} trước khi chạy hàng chờ Podcast.")
            return

        spk1_name, _, ok1, spk2_name, _, ok2 = self._resolve_multi_voices()
        if not ok1:
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng cho Speaker 1: '{spk1_name}'.")
            return
        if not ok2:
            QMessageBox.warning(self, "Warning", f"Không tìm thấy profile giọng cho Speaker 2: '{spk2_name}'.")
            return

        pending_items = [it for it in self.multi_queue if it["status"] != "done"]
        if not pending_items:
            reply = QMessageBox.question(
                self,
                "Khởi động lại",
                "Tất cả kịch bản hội thoại trong hàng chờ đã hoàn thành. Bạn có muốn đặt lại trạng thái và chạy lại từ đầu không?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                for it in self.multi_queue:
                    it["status"] = "pending"
                    it["error_msg"] = ""
                self.refresh_multi_queue_table()
            else:
                return

        self.is_multi_queue_running = True
        self.set_controls_enabled(False)
        self.btn_stop_multi_queue.setEnabled(True)
        self.log(f"🚀 [Hàng Chờ Podcast] Bắt đầu xử lý hàng chờ kịch bản ({len(self.multi_queue)} file)...")
        self.process_next_multi_queue_item()

    def process_next_multi_queue_item(self):
        if not self.is_multi_queue_running:
            self._on_multi_queue_finished_all(stopped=True)
            return

        next_idx = -1
        for idx, item in enumerate(self.multi_queue):
            if item["status"] == "pending":
                next_idx = idx
                break

        if next_idx == -1:
            self._on_multi_queue_finished_all(stopped=False)
            return

        self.multi_queue_current_index = next_idx
        item = self.multi_queue[next_idx]
        item["status"] = "running"
        self.refresh_multi_queue_table()

        text = self._read_file_text(item["file_path"])
        if not text:
            item["status"] = "error"
            item["error_msg"] = "File rỗng hoặc không đọc được nội dung."
            self.log(f"⚠️ [Hàng Chờ Podcast] File '{item['filename']}' rỗng, tự động bỏ qua sang file kế tiếp.")
            self.refresh_multi_queue_table()
            QTimer.singleShot(200, self.process_next_multi_queue_item)
            return

        spk1_name, spk1_path, _, spk2_name, spk2_path, _ = self._resolve_multi_voices()
        pause_sec = self.slider_multi_pause.value() / 10.0
        kwargs = self._build_multi_synthesis_kwargs()

        self.lbl_overall.setText(f"Podcast Queue [{next_idx + 1}/{len(self.multi_queue)}]: {item['filename']}...")
        self.progress_overall.setValue(5)
        self.status_updated.emit(self.workflow_id, "running", f"Podcast Queue {next_idx + 1}/{len(self.multi_queue)}")

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        split_files = self.chk_multi_split.isChecked() if hasattr(self, 'chk_multi_split') else False
        merge_master = self.chk_multi_merge.isChecked() if hasattr(self, 'chk_multi_merge') else True
        naming_fmt = (
            "seq_name_turn"
            if (hasattr(self, 'cb_multi_naming') and self.cb_multi_naming.currentIndex() == 1)
            else "name_turn"
        )
        out_folder = self.txt_multi_output_wav.text().strip() or self.default_output_dir
        base_name = os.path.splitext(item["filename"])[0]
        split_out_dir = os.path.join(out_folder, base_name) if split_files else out_folder

        self.multi_queue_worker = MultiSpeakerSynthesisWorker(
            text=text,
            spk1_path=spk1_path,
            spk2_path=spk2_path,
            pause_duration=pause_sec,
            kwargs=kwargs,
            colab_client=self.colab_client,
            split_files=split_files,
            merge_master=merge_master,
            output_dir=split_out_dir,
            naming_format=naming_fmt,
            spk1_name=spk1_name,
            spk2_name=spk2_name,
        )
        self.multi_queue_worker.progress.connect(self.on_synth_progress)
        self.multi_queue_worker.segment_done.connect(
            lambda seq, fp: self.log(f"✅ [Hàng Chờ Podcast] Đoạn {seq:02d} -> {os.path.basename(fp)}")
        )
        self.multi_queue_worker.finished.connect(self.on_multi_queue_item_finished)
        self.multi_queue_worker.start()

    def on_multi_queue_item_finished(self, waveform, sr, error):
        self.elapsed_timer.stop()
        if self.multi_queue_current_index < 0 or self.multi_queue_current_index >= len(self.multi_queue):
            return

        item = self.multi_queue[self.multi_queue_current_index]
        if error:
            item["status"] = "error"
            item["error_msg"] = str(error)
            self.log(f"❌ [Hàng Chờ Podcast] Lỗi kịch bản '{item['filename']}': {error}")
        else:
            out_folder = self.txt_multi_output_wav.text().strip() or self.default_output_dir
            base_name = os.path.splitext(item["filename"])[0]
            out_file = os.path.join(out_folder, f"{base_name}.wav")
            gen_files = getattr(self.multi_queue_worker, "generated_files", []) if hasattr(self, "multi_queue_worker") else []
            try:
                os.makedirs(out_folder, exist_ok=True)
                if len(waveform) > 0:
                    sf.write(out_file, waveform, sr or DEFAULT_SAMPLE_RATE)
                    item["out_file"] = out_file
                    self.last_output_path = out_file
                elif gen_files:
                    item["out_file"] = gen_files[0]
                    self.last_output_path = gen_files[0]
                item["status"] = "done"
                if gen_files and len(waveform) > 0:
                    self.log(f"✅ [Hàng Chờ Podcast] Hoàn tất ({self.multi_queue_current_index + 1}/{len(self.multi_queue)}): '{item['filename']}' -> {len(gen_files)} file lẻ + '{os.path.basename(out_file)}'")
                elif gen_files:
                    self.log(f"✅ [Hàng Chờ Podcast] Hoàn tất ({self.multi_queue_current_index + 1}/{len(self.multi_queue)}): '{item['filename']}' -> Đã tách {len(gen_files)} file voice lẻ")
                else:
                    self.log(f"✅ [Hàng Chờ Podcast] Hoàn tất ({self.multi_queue_current_index + 1}/{len(self.multi_queue)}): '{item['filename']}' -> '{os.path.basename(out_file)}'")
            except Exception as e:
                item["status"] = "error"
                item["error_msg"] = f"Lỗi lưu file: {e}"
                self.log(f"❌ [Hàng Chờ Podcast] Lỗi ghi file '{out_file}': {e}")

        try:
            if hasattr(self, 'colab_client') and self.colab_client.is_configured():
                self.colab_client.purge_cache()
        except Exception:
            pass

        self.refresh_multi_queue_table()

        if self.is_multi_queue_running:
            QTimer.singleShot(800, self.process_next_multi_queue_item)

    def stop_multi_queue(self):
        self.is_multi_queue_running = False
        if hasattr(self, 'multi_queue_worker') and self.multi_queue_worker.isRunning():
            self.multi_queue_worker.stop()
            self.multi_queue_worker.wait()

        if 0 <= self.multi_queue_current_index < len(self.multi_queue):
            curr_item = self.multi_queue[self.multi_queue_current_index]
            if curr_item["status"] == "running":
                curr_item["status"] = "pending"
                curr_item["error_msg"] = "Đã dừng bởi người dùng"
            self.refresh_multi_queue_table()

        self._on_multi_queue_finished_all(stopped=True)
        self.log("⏹️ [Hàng Chờ Podcast] Đã dừng xử lý hàng chờ kịch bản hội thoại.")

    def _on_multi_queue_finished_all(self, stopped=False):
        self.is_multi_queue_running = False
        self.multi_queue_current_index = -1
        self.elapsed_timer.stop()

        self.set_controls_enabled(True)

        self.lbl_overall.setText("Overall: Idle")
        self.lbl_overall_val.setText("0%")
        self.progress_overall.setValue(0)
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if not stopped and self.multi_queue:
            done_cnt = sum(1 for it in self.multi_queue if it["status"] == "done")
            total = len(self.multi_queue)
            QMessageBox.information(
                self.window(),
                f"🎉 Hoàn Thành Hàng Chờ Podcast · {self.workflow_name}",
                f"[{self.workflow_name}] Đã xử lý xong hàng chờ kịch bản hội thoại!\n\n"
                f"📊 Kết quả: {done_cnt}/{total} kịch bản hoàn tất thành công.\n"
                f"📁 File audio đã được lưu tại thư mục:\n{self.txt_multi_output_wav.text()}"
            )
