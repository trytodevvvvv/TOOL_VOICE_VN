"""
Voice Clone Tab Mixin (Single & Batch Text Voice Cloning / Preset Synthesis) for VieNeu-TTS v3 Turbo
"""
import os
import json
import time
import soundfile as sf
import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QLineEdit, QTextEdit, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QFileDialog, QMessageBox, QGroupBox,
    QSplitter, QSlider, QComboBox, QCheckBox, QFormLayout, QFrame,
    QSizePolicy
)

from vieneu_studio.workers import SynthesisWorker, VoiceCreateWorker
from vieneu_studio.models.config import VieNeuGenerationConfig
from vieneu_studio.utils.voice_utils import (
    sanitize_instruct_input,
    filter_clone_metadata_instruct,
    is_preset_voice,
    make_preset_prompt_ref,
    VIENEU_SAMPLING_PRESETS,
)
from vieneu_studio.gui.styles import apply_elevated_shadow, apply_neon_button_glow


class VoiceCloneTabMixin:
    """Mixin containing all UI building and logic for Voice Clone Tab."""

    def create_voice_clone_tab(self):
        tab = QWidget()
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        tab_layout.setSpacing(0)

        self.clone_splitter = QSplitter(Qt.Horizontal)
        self.clone_splitter.setHandleWidth(6)
        self.clone_splitter.setChildrenCollapsible(False)

        # =====================================================================
        # LEFT PANE: Script Editor, Voice Card, Export Mode & Action Bar
        # =====================================================================
        left_widget = QWidget()
        left_widget.setMinimumWidth(380)
        left_col = QVBoxLayout(left_widget)
        left_col.setContentsMargins(4, 4, 6, 4)
        left_col.setSpacing(6)

        # 1. Spacious Script Editor Card
        editor_card = QFrame()
        editor_card.setObjectName("editorCard")
        apply_elevated_shadow(editor_card, blur_radius=32, offset_y=7, alpha=170)
        editor_card_layout = QVBoxLayout(editor_card)
        editor_card_layout.setContentsMargins(12, 9, 12, 9)
        editor_card_layout.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        text_lbl = QLabel("📝 Kịch Bản / Văn Bản Lồng Tiếng (VieNeu 48kHz)")
        text_lbl.setStyleSheet("font-weight: 700; font-size: 13px;")
        header_row.addWidget(text_lbl)
        header_row.addStretch()

        self.lbl_char_count = QLabel("Character: 0")
        self.lbl_char_count.setAlignment(Qt.AlignCenter)
        self.lbl_char_count.setStyleSheet("""
            QLabel {
                color: #3b82f6;
                font-weight: 700;
                font-size: 11px;
                padding: 3px 10px;
                background: rgba(37, 99, 235, 0.10);
                border: 1px solid rgba(59, 130, 246, 0.30);
                border-radius: 6px;
                min-width: 95px;
            }
        """)
        header_row.addWidget(self.lbl_char_count)
        editor_card_layout.addLayout(header_row)

        self.txt_synth_text = QTextEdit()
        self.txt_synth_text.setMinimumHeight(64)
        self.txt_synth_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.txt_synth_text.setPlaceholderText(
            "Nhập văn bản tiếng Việt / song ngữ Anh-Việt hoặc dán kịch bản nhiều dòng...\n"
            "• Thẻ biểu cảm gốc VieNeu: [cười], [thở dài], [hắng giọng] | Ngắt nghỉ: [pause:0.5s]\n"
            "• Chọn '[Preset] ...' để dùng 23+ giọng chuẩn phòng thu có sẵn, hoặc giọng Clone (.pt) của riêng bạn."
        )
        self.txt_synth_text.textChanged.connect(self.update_char_count)
        editor_card_layout.addWidget(self.txt_synth_text, stretch=1)
        left_col.addWidget(editor_card, stretch=3)

        # 2. Compact Voice Profile & Style Card
        voice_card = QFrame()
        voice_card.setObjectName("editorCard")
        apply_elevated_shadow(voice_card, blur_radius=30, offset_y=6, alpha=165)
        voice_card_layout = QVBoxLayout(voice_card)
        voice_card_layout.setContentsMargins(12, 8, 12, 8)
        voice_card_layout.setSpacing(6)

        lbl_voice_hdr = QLabel("🎙️ Chọn Giọng Đọc (Preset VieNeu & Voice Clone)")
        lbl_voice_hdr.setStyleSheet("font-weight: 700; font-size: 12px;")
        voice_card_layout.addWidget(lbl_voice_hdr)

        created_voice_layout = QHBoxLayout()
        created_voice_layout.setSpacing(6)
        cv_lbl = QLabel("Giọng mẫu:")
        cv_lbl.setMinimumWidth(82)
        cv_lbl.setStyleSheet("font-weight: 600; font-size: 12px;")
        created_voice_layout.addWidget(cv_lbl)
        self.cb_created_voice = QComboBox()
        self.cb_created_voice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_created_voice.setMinimumContentsLength(14)
        self.cb_created_voice.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.cb_created_voice.activated.connect(self.on_voice_selected)
        created_voice_layout.addWidget(self.cb_created_voice, stretch=1)

        self.btn_refresh_voice = QPushButton("🔄 Tải lại")
        self.btn_refresh_voice.setProperty("class", "btnSecondary")
        self.btn_refresh_voice.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_refresh_voice.setToolTip("Làm mới danh sách giọng Preset & file giọng Clone (.pt)")
        self.btn_refresh_voice.clicked.connect(self.refresh_created_voices)
        created_voice_layout.addWidget(self.btn_refresh_voice)

        self.btn_open_lib_clone = QPushButton("🎧 Thư Viện")
        self.btn_open_lib_clone.setProperty("class", "btnSecondary")
        self.btn_open_lib_clone.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_open_lib_clone.setToolTip("Mở Thư Viện Giọng Nói để duyệt giọng Preset VieNeu, nghe thử và chọn giọng")
        self.btn_open_lib_clone.clicked.connect(lambda: self.open_voice_library_modal(self.cb_created_voice))
        created_voice_layout.addWidget(self.btn_open_lib_clone)

        self.btn_add_voice_quick = QPushButton("➕ Tạo mới")
        self.btn_add_voice_quick.setProperty("class", "btnSecondary")
        self.btn_add_voice_quick.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_add_voice_quick.clicked.connect(self.open_create_voice_modal)
        created_voice_layout.addWidget(self.btn_add_voice_quick)
        voice_card_layout.addLayout(created_voice_layout)

        instruct_layout = QHBoxLayout()
        instruct_layout.setSpacing(6)
        inst_lbl = QLabel("Ghi chú ngữ điệu:")
        inst_lbl.setMinimumWidth(82)
        inst_lbl.setStyleSheet("font-weight: 600; font-size: 12px;")
        instruct_layout.addWidget(inst_lbl)
        self.txt_instruct = QLineEdit()
        self.txt_instruct.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.txt_instruct.setPlaceholderText("VieNeu đọc cảm xúc theo giọng mẫu/Preset & thẻ [cười], [thở dài], [hắng giọng], [pause:0.5s]")
        instruct_layout.addWidget(self.txt_instruct, stretch=1)
        voice_card_layout.addLayout(instruct_layout)

        left_col.addWidget(voice_card)

        # 3. Compact Output Mode & Folder Card (1-of-2 Mutually Exclusive)
        clone_opt_box = QFrame()
        clone_opt_box.setObjectName("editorCard")
        apply_elevated_shadow(clone_opt_box, blur_radius=30, offset_y=6, alpha=165)
        self.grp_clone_export_opts = clone_opt_box
        clone_opt_layout = QVBoxLayout(clone_opt_box)
        clone_opt_layout.setContentsMargins(12, 8, 12, 8)
        clone_opt_layout.setSpacing(6)

        lbl_opt_hdr = QLabel("⚙️ Tùy Chọn Xuất Audio 48kHz (Ghép Tổng / Tách Lẻ)")
        lbl_opt_hdr.setStyleSheet("font-weight: 700; font-size: 12px;")
        clone_opt_layout.addWidget(lbl_opt_hdr)

        clone_chk_row = QHBoxLayout()
        clone_chk_row.setSpacing(14)
        self.chk_clone_merge = QCheckBox("Ghép 1 file tổng (Master)")
        self.chk_clone_merge.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_clone_merge.setMinimumHeight(24)
        self.chk_clone_merge.setChecked(True)
        self.chk_clone_split = QCheckBox("Tách lẻ từng câu")
        self.chk_clone_split.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_clone_split.setMinimumHeight(24)
        self.chk_clone_split.setChecked(False)
        self.chk_clone_merge.toggled.connect(self._on_clone_merge_toggled)
        self.chk_clone_split.toggled.connect(self._on_clone_split_toggled)
        clone_chk_row.addWidget(self.chk_clone_merge)
        clone_chk_row.addWidget(self.chk_clone_split)
        clone_chk_row.addStretch(1)
        clone_opt_layout.addLayout(clone_chk_row)

        self.clone_naming_row_widget = QWidget()
        self.clone_naming_row_widget.setMinimumHeight(28)
        clone_naming_row = QHBoxLayout(self.clone_naming_row_widget)
        clone_naming_row.setContentsMargins(0, 0, 0, 0)
        clone_naming_row.setSpacing(8)
        self.cb_clone_split_mode = QComboBox()
        self.cb_clone_split_mode.setFixedHeight(26)
        self.cb_clone_split_mode.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.cb_clone_split_mode.setStyleSheet("QComboBox { min-height: 18px; padding: 1px 24px 1px 9px; font-size: 11.5px; }")
        self.cb_clone_split_mode.addItem("Từng câu đơn (Khuyến nghị)", "sentence")
        self.cb_clone_split_mode.addItem("Từng dòng / đoạn", "line")
        self.cb_clone_split_mode.setToolTip(
            "• Từng câu đơn (Khuyến nghị): Tách từng câu hoàn chỉnh (mỗi câu 1 file, đọc mượt sạch lỗi nhất).\n"
            "• Từng dòng / đoạn: Mỗi đoạn xuống dòng xuất thành 1 file riêng."
        )
        self.cb_clone_split_mode.setEnabled(False)
        self.cb_clone_split_mode.currentIndexChanged.connect(lambda _: self.save_parent_workflows())
        clone_naming_row.addWidget(self.cb_clone_split_mode)

        self.cb_clone_naming = QComboBox()
        self.cb_clone_naming.setFixedHeight(26)
        self.cb_clone_naming.setStyleSheet("QComboBox { min-height: 18px; padding: 1px 24px 1px 9px; font-size: 11.5px; }")
        self.cb_clone_naming.addItem("[Tên Giọng]_[Lượt].wav (vd: Minh_Duc_1.wav)")
        self.cb_clone_naming.addItem("[STT]_[Tên Giọng]_[Lượt].wav (vd: 001_Minh_Duc_1.wav)")
        self.cb_clone_naming.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_clone_naming.setMinimumContentsLength(22)
        self.cb_clone_naming.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.cb_clone_naming.setToolTip("Quy tắc đặt tên file lẻ khi tách từng câu")
        self.cb_clone_naming.setEnabled(False)
        self.cb_clone_naming.currentIndexChanged.connect(lambda _: self.save_parent_workflows())
        clone_naming_row.addWidget(self.cb_clone_naming, stretch=1)
        self.clone_naming_row_widget.setVisible(False)
        clone_opt_layout.addWidget(self.clone_naming_row_widget)

        output_layout = QHBoxLayout()
        output_layout.setSpacing(6)
        out_lbl = QLabel("Thư mục:")
        out_lbl.setMinimumWidth(82)
        out_lbl.setStyleSheet("font-weight: 600; font-size: 12px;")
        output_layout.addWidget(out_lbl)
        self.txt_output_wav = QLineEdit()
        self.txt_output_wav.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.txt_output_wav.setMinimumWidth(140)
        self.txt_output_wav.setText(self.default_output_dir)
        self.txt_output_wav.editingFinished.connect(self.on_output_dir_edited)
        output_layout.addWidget(self.txt_output_wav, stretch=1)

        btn_output_browse = QPushButton("📁 Chọn...")
        btn_output_browse.setProperty("class", "btnSecondary")
        btn_output_browse.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_srt_output_browse = btn_output_browse
        self.btn_output_browse = btn_output_browse
        btn_output_browse.clicked.connect(self.browse_output)
        output_layout.addWidget(btn_output_browse)

        self.btn_open_folder = QPushButton("📂 Mở")
        self.btn_open_folder.setProperty("class", "btnSecondary")
        self.btn_open_folder.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_open_folder.setToolTip("Mở thư mục xuất âm thanh")
        self.btn_open_folder.clicked.connect(self.open_output_folder)
        output_layout.addWidget(self.btn_open_folder)
        clone_opt_layout.addLayout(output_layout)

        left_col.addWidget(clone_opt_box)

        # 4. Primary Action Buttons Bar
        btn_action_layout = QHBoxLayout()
        btn_action_layout.setSpacing(8)
        self.btn_open_last = QPushButton("🔊 Nghe File Cuối")
        self.btn_open_last.setProperty("class", "btnSecondary")
        self.btn_open_last.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_open_last.clicked.connect(self.open_last_output)
        self.btn_generate = QPushButton("✨ Generate VieNeu Audio")
        self.btn_generate.setProperty("class", "btnPrimaryAction")
        self.btn_generate.clicked.connect(self.generate_clone)
        apply_neon_button_glow(self.btn_generate)
        self.btn_stop = QPushButton("⏹️ Stop")
        self.btn_stop.setProperty("class", "btnDanger")
        self.btn_stop.setMinimumWidth(90)
        self.btn_stop.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_stop.clicked.connect(self.stop_synth)
        self.btn_stop.setEnabled(False)

        btn_action_layout.addWidget(self.btn_open_last)
        btn_action_layout.addWidget(self.btn_generate, stretch=2)
        btn_action_layout.addWidget(self.btn_stop)
        left_col.addLayout(btn_action_layout)

        self.clone_splitter.addWidget(left_widget)

        # =====================================================================
        # RIGHT PANE: Generation Settings & Batch Script Queue
        # =====================================================================
        right_widget = QWidget()
        right_widget.setMinimumWidth(380)
        right_col = QVBoxLayout(right_widget)
        right_col.setContentsMargins(6, 4, 4, 4)
        right_col.setSpacing(8)

        # 1. Generation Settings Box (VieNeu Sampling Parameters)
        gen_box = QGroupBox("🎛️ VieNeu Sampling Settings (Thông Số AI 48kHz)")
        apply_elevated_shadow(gen_box, blur_radius=32, offset_y=7, alpha=170)
        self.grp_gen_settings = gen_box
        gen_main_layout = QVBoxLayout(gen_box)
        gen_main_layout.setContentsMargins(10, 8, 10, 8)
        gen_main_layout.setSpacing(6)

        top_row1 = QHBoxLayout()
        top_row1.setSpacing(10)

        lbl_lang = QLabel("Language:")
        lbl_lang.setStyleSheet("font-weight: 600; font-size: 12px;")
        top_row1.addWidget(lbl_lang)

        self.cb_lang = QComboBox()
        self.cb_lang.addItems(["Vietnamese", "English", "Auto"])
        self.cb_lang.setCurrentText("Vietnamese")
        self.cb_lang.setMinimumWidth(115)
        top_row1.addWidget(self.cb_lang)
        top_row1.addStretch()

        self.chk_fast_transfer = QCheckBox("⚡ Tải siêu tốc (Fast)")
        self.chk_fast_transfer.setChecked(True)
        self.chk_fast_transfer.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_fast_transfer.setToolTip(
            "Bật để nén âm thanh tối ưu khi tải từ Colab/Kaggle qua Cloudflare.\n"
            "File lưu vào máy vẫn giải mã ra .wav 48.000 Hz sắc nét.\n"
            "Bỏ tích nếu muốn truyền tải 100% FLAC Lossless nguyên bản."
        )
        top_row1.addWidget(self.chk_fast_transfer)
        gen_main_layout.addLayout(top_row1)

        # 2 columns x 3 rows grid so every switch fits without horizontal clipping on narrow panes
        self.top_switches_grid = QGridLayout()
        self.top_switches_grid.setContentsMargins(0, 2, 0, 2)
        self.top_switches_grid.setHorizontalSpacing(14)
        self.top_switches_grid.setVerticalSpacing(5)

        self.chk_use_ref_codes = QCheckBox("Use Ref Codes")
        self.chk_use_ref_codes.setChecked(True)
        self.chk_use_ref_codes.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_use_ref_codes.setToolTip(
            "Bật: giữ sắc thái 48kHz của đoạn audio mẫu (hãy dùng mẫu nói liền mạch 5–8s đúng nhịp đọc bản tin).\n"
            "Tắt: chỉ dùng Speaker Embedding — giải quyết dứt điểm lỗi ngắt nghỉ chậm nếu file mẫu đọc theo kiểu kể chuyện chậm."
        )
        self.chk_use_ref_codes.toggled.connect(self.on_use_ref_codes_toggled)

        self.chk_denoise = QCheckBox("Denoise")
        self.chk_denoise.setChecked(True)
        self.chk_denoise.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_preprocess = QCheckBox("Preprocess")
        self.chk_preprocess.setChecked(True)
        self.chk_preprocess.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_postprocess = QCheckBox("Postprocess")
        self.chk_postprocess.setChecked(True)
        self.chk_postprocess.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_auto_qa = QCheckBox("Auto-QA")
        self.chk_auto_qa.setChecked(True)
        self.chk_auto_qa.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.chk_auto_qa.setToolTip(
            "Tự động kiểm duyệt 2 lớp trên GPU Colab/Kaggle sau khi sinh từng câu:\n"
            "• Lớp 1 (Sóng âm): Phát hiện khựng/ngắt nghỉ vô lý (>= 0.48s) giữa cụm từ → tự đọc lại.\n"
            "• Lớp 2 (Whisper ASR): Phát hiện nuốt chữ, sai chữ hoặc lặp chữ → tự đọc lại và chọn bản sạch nhất."
        )
        self.chk_auto_qa.toggled.connect(lambda _: self.save_parent_workflows())

        self.top_switches_grid.addWidget(self.chk_use_ref_codes, 0, 0)
        self.top_switches_grid.addWidget(self.chk_denoise, 0, 1)
        self.top_switches_grid.addWidget(self.chk_preprocess, 1, 0)
        self.top_switches_grid.addWidget(self.chk_postprocess, 1, 1)
        self.top_switches_grid.addWidget(self.chk_auto_qa, 2, 0, 1, 2)
        self.top_switches_grid.setColumnStretch(0, 1)
        self.top_switches_grid.setColumnStretch(1, 1)
        gen_main_layout.addLayout(self.top_switches_grid)

        top_row3 = QHBoxLayout()
        top_row3.setSpacing(8)
        lbl_preset = QLabel("Nhịp điệu AI:")
        lbl_preset.setStyleSheet("font-weight: 600; font-size: 12px;")
        top_row3.addWidget(lbl_preset)
        self.cb_prosody_preset = QComboBox()
        for p_key, p_meta in VIENEU_SAMPLING_PRESETS.items():
            self.cb_prosody_preset.addItem(p_meta["name"], p_key)
        self.cb_prosody_preset.addItem("🎛️ Tùy chỉnh thủ công", "custom")
        self.cb_prosody_preset.setToolTip(
            "Chọn nhanh bộ tham số VieNeu-TTS v3 Turbo (Temperature / Top-P / Top-K / Rep Penalty)."
        )
        self.cb_prosody_preset.currentIndexChanged.connect(self._on_prosody_preset_changed)
        top_row3.addWidget(self.cb_prosody_preset, stretch=1)
        gen_main_layout.addLayout(top_row3)

        # Sliders 2 Columns
        sliders_layout = QHBoxLayout()
        sliders_layout.setSpacing(12)

        # Left Column Sliders
        col1_form = QFormLayout()
        col1_form.setVerticalSpacing(4)
        col1_form.setHorizontalSpacing(6)
        col1_form.setContentsMargins(0, 0, 0, 0)

        # Temperature (0.10 .. 1.50)
        self.slider_temp = QSlider(Qt.Horizontal)
        self.slider_temp.setRange(10, 150)
        self.slider_temp.setValue(80)
        self.lbl_temp = QLabel("0.80")
        self.lbl_temp.setProperty("pill", "true")
        self.lbl_temp.setAlignment(Qt.AlignCenter)
        self.lbl_temp.setMinimumWidth(40)
        self.slider_temp.setToolTip("Độ linh hoạt ngữ điệu VieNeu (khuyên dùng: 0.80–0.85 cho bản tin bóng đá giàu cảm xúc & kể chuyện tự nhiên).")
        self.slider_temp.valueChanged.connect(self.on_temp_value_changed)
        self.slider_temp.sliderReleased.connect(self.save_parent_workflows)
        h_temp = QHBoxLayout()
        h_temp.addWidget(self.slider_temp)
        h_temp.addWidget(self.lbl_temp)
        col1_form.addRow("Temp", h_temp)

        # Speed (0.50 .. 1.50)
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(50, 150)
        self.slider_speed.setValue(100)
        self.lbl_speed = QLabel("1.00")
        self.lbl_speed.setProperty("pill", "true")
        self.lbl_speed.setAlignment(Qt.AlignCenter)
        self.lbl_speed.setMinimumWidth(40)
        self.slider_speed.setToolTip("Điều chỉnh tốc độ đọc (giữ nguyên cao độ tự nhiên ở hậu kỳ khi khác 1.00).")
        self.slider_speed.valueChanged.connect(self.on_speed_value_changed)
        self.slider_speed.sliderReleased.connect(self.save_parent_workflows)
        h_speed = QHBoxLayout()
        h_speed.addWidget(self.slider_speed)
        h_speed.addWidget(self.lbl_speed)
        col1_form.addRow("Speed", h_speed)

        # Top-P (0.10 .. 1.00)
        self.slider_top_p = QSlider(Qt.Horizontal)
        self.slider_top_p.setRange(10, 100)
        self.slider_top_p.setValue(95)
        self.lbl_top_p = QLabel("0.95")
        self.lbl_top_p.setProperty("pill", "true")
        self.lbl_top_p.setAlignment(Qt.AlignCenter)
        self.lbl_top_p.setMinimumWidth(40)
        self.slider_top_p.setToolTip("Ngưỡng tích lũy Nucleus Sampling (mặc định 0.95).")
        self.slider_top_p.valueChanged.connect(self.on_top_p_value_changed)
        self.slider_top_p.sliderReleased.connect(self.save_parent_workflows)
        h_topp = QHBoxLayout()
        h_topp.addWidget(self.slider_top_p)
        h_topp.addWidget(self.lbl_top_p)
        col1_form.addRow("Top-P", h_topp)

        sliders_layout.addLayout(col1_form, stretch=1)

        # Right Column Sliders
        col2_form = QFormLayout()
        col2_form.setVerticalSpacing(4)
        col2_form.setHorizontalSpacing(6)
        col2_form.setContentsMargins(0, 0, 0, 0)

        # Top-K (1 .. 100)
        self.slider_top_k = QSlider(Qt.Horizontal)
        self.slider_top_k.setRange(1, 100)
        self.slider_top_k.setValue(25)
        self.lbl_top_k = QLabel("25")
        self.lbl_top_k.setProperty("pill", "true")
        self.lbl_top_k.setAlignment(Qt.AlignCenter)
        self.lbl_top_k.setMinimumWidth(40)
        self.slider_top_k.setToolTip("Số lượng mã âm thanh ứng viên (mặc định 25, giảm còn 18-22 để đọc chắc chữ nhất).")
        self.slider_top_k.valueChanged.connect(self.on_top_k_value_changed)
        self.slider_top_k.sliderReleased.connect(self.save_parent_workflows)
        h_topk = QHBoxLayout()
        h_topk.addWidget(self.slider_top_k)
        h_topk.addWidget(self.lbl_top_k)
        col2_form.addRow("Top-K", h_topk)

        # Rep Penalty (1.00 .. 2.00)
        self.slider_rep_penalty = QSlider(Qt.Horizontal)
        self.slider_rep_penalty.setRange(100, 200)
        self.slider_rep_penalty.setValue(120)
        self.lbl_rep_penalty = QLabel("1.20")
        self.lbl_rep_penalty.setProperty("pill", "true")
        self.lbl_rep_penalty.setAlignment(Qt.AlignCenter)
        self.lbl_rep_penalty.setMinimumWidth(40)
        self.slider_rep_penalty.setToolTip("Phạt lặp từ/lặp âm tiết (mặc định chuẩn VieNeu: 1.20).")
        self.slider_rep_penalty.valueChanged.connect(self.on_rep_penalty_value_changed)
        self.slider_rep_penalty.sliderReleased.connect(self.save_parent_workflows)
        h_rep = QHBoxLayout()
        h_rep.addWidget(self.slider_rep_penalty)
        h_rep.addWidget(self.lbl_rep_penalty)
        col2_form.addRow("Rep Pen", h_rep)

        # Duration (Auto)
        self.slider_duration = QSlider(Qt.Horizontal)
        self.slider_duration.setRange(0, 60)
        self.slider_duration.setValue(0)
        self.lbl_duration = QLabel("Auto")
        self.lbl_duration.setProperty("pill", "true")
        self.lbl_duration.setAlignment(Qt.AlignCenter)
        self.lbl_duration.setMinimumWidth(40)
        self.slider_duration.valueChanged.connect(lambda v: self.lbl_duration.setText(f"{v}s" if v > 0 else "Auto"))
        h_dur = QHBoxLayout()
        h_dur.addWidget(self.slider_duration)
        h_dur.addWidget(self.lbl_duration)
        col2_form.addRow("Duration", h_dur)

        sliders_layout.addLayout(col2_form, stretch=1)
        gen_main_layout.addLayout(sliders_layout)

        right_col.addWidget(gen_box)

        # 2. Batch Script Queue Box (.txt)
        queue_box = QGroupBox("📋 Hàng Chờ Kịch Bản Hàng Loạt (.txt)")
        apply_elevated_shadow(queue_box, blur_radius=32, offset_y=7, alpha=170)
        self.grp_batch_queue = queue_box
        queue_layout = QVBoxLayout(queue_box)
        queue_layout.setContentsMargins(10, 10, 10, 10)
        queue_layout.setSpacing(6)

        q_btn_bar = QHBoxLayout()
        q_btn_bar.setSpacing(6)

        self.btn_add_queue_files = QPushButton("➕ Thêm File (.txt)")
        self.btn_add_queue_files.setProperty("class", "btnSecondary")
        self.btn_add_queue_files.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_add_queue_files.setToolTip("Chọn 1 hoặc nhiều file kịch bản .txt")
        self.btn_add_queue_files.clicked.connect(self.add_queue_files)
        q_btn_bar.addWidget(self.btn_add_queue_files)

        self.btn_add_queue_folder = QPushButton("📁 Thêm Thư Mục")
        self.btn_add_queue_folder.setProperty("class", "btnSecondary")
        self.btn_add_queue_folder.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_add_queue_folder.setToolTip("Quét tất cả file .txt trong một thư mục")
        self.btn_add_queue_folder.clicked.connect(self.add_queue_folder)
        q_btn_bar.addWidget(self.btn_add_queue_folder)

        self.btn_remove_queue_selected = QPushButton("🗑️ Xóa")
        self.btn_remove_queue_selected.setProperty("class", "btnSecondary")
        self.btn_remove_queue_selected.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_remove_queue_selected.setToolTip("Xóa các kịch bản đang chọn khỏi hàng chờ")
        self.btn_remove_queue_selected.clicked.connect(self.remove_queue_selected)
        q_btn_bar.addWidget(self.btn_remove_queue_selected)

        self.btn_clear_queue = QPushButton("🧹 Xóa Hết")
        self.btn_clear_queue.setProperty("class", "btnSecondary")
        self.btn_clear_queue.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_clear_queue.setToolTip("Làm sạch toàn bộ hàng chờ")
        self.btn_clear_queue.clicked.connect(self.clear_queue)
        q_btn_bar.addWidget(self.btn_clear_queue)

        queue_layout.addLayout(q_btn_bar)

        self.tbl_queue = QTableWidget(0, 4)
        self.tbl_queue.setHorizontalHeaderLabels(["#", "Tên File Kịch Bản", "Ký tự", "Trạng thái"])
        self.tbl_queue.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_queue.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tbl_queue.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_queue.verticalHeader().setVisible(False)
        self.tbl_queue.setShowGrid(False)
        self.tbl_queue.setAlternatingRowColors(True)
        self.tbl_queue.horizontalHeader().setStretchLastSection(True)
        self.tbl_queue.setColumnWidth(0, 36)
        self.tbl_queue.setColumnWidth(1, 210)
        self.tbl_queue.setColumnWidth(2, 65)
        self.tbl_queue.itemDoubleClicked.connect(self.on_queue_item_double_clicked)
        queue_layout.addWidget(self.tbl_queue, stretch=1)

        q_ctrl_frame = QFrame()
        q_ctrl_bar = QHBoxLayout(q_ctrl_frame)
        q_ctrl_bar.setContentsMargins(4, 4, 4, 4)
        q_ctrl_bar.setSpacing(10)

        self.lbl_queue_status = QLabel("Hàng chờ: 0 kịch bản")
        self.lbl_queue_status.setStyleSheet("font-size: 11.5px; font-weight: 700;")
        q_ctrl_bar.addWidget(self.lbl_queue_status, stretch=1)

        self.btn_start_queue = QPushButton("▶️ Chạy Hàng Chờ")
        self.btn_start_queue.setProperty("class", "btnPrimaryAction")
        self.btn_start_queue.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_start_queue.setToolTip("Xử lý lần lượt từng kịch bản trong hàng chờ")
        self.btn_start_queue.clicked.connect(self.start_queue)
        q_ctrl_bar.addWidget(self.btn_start_queue)

        self.btn_stop_queue = QPushButton("⏹️ Dừng Hàng Chờ")
        self.btn_stop_queue.setProperty("class", "btnDanger")
        self.btn_stop_queue.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_stop_queue.setEnabled(False)
        self.btn_stop_queue.setToolTip("Dừng quá trình xử lý hàng chờ")
        self.btn_stop_queue.clicked.connect(self.stop_queue)
        q_ctrl_bar.addWidget(self.btn_stop_queue)

        queue_layout.addWidget(q_ctrl_frame)

        right_col.addWidget(queue_box, stretch=1)
        self.clone_splitter.addWidget(right_widget)
        self.clone_splitter.setStretchFactor(0, 56)
        self.clone_splitter.setStretchFactor(1, 44)
        self.clone_splitter.setSizes([640, 480])

        tab_layout.addWidget(self.clone_splitter)
        self.tabs.addTab(tab, "Voice clone")

    def _on_clone_merge_toggled(self, checked: bool):
        if hasattr(self, 'chk_clone_split'):
            self.chk_clone_split.blockSignals(True)
            self.chk_clone_split.setChecked(not checked)
            self.chk_clone_split.blockSignals(False)
        is_split = self.chk_clone_split.isChecked() if hasattr(self, 'chk_clone_split') else (not checked)
        if hasattr(self, 'cb_clone_split_mode'):
            self.cb_clone_split_mode.setEnabled(is_split)
        if hasattr(self, 'cb_clone_naming'):
            self.cb_clone_naming.setEnabled(is_split)
        if hasattr(self, 'clone_naming_row_widget'):
            self.clone_naming_row_widget.setVisible(is_split)
        self.save_parent_workflows()

    def _on_clone_split_toggled(self, checked: bool):
        if hasattr(self, 'chk_clone_merge'):
            self.chk_clone_merge.blockSignals(True)
            self.chk_clone_merge.setChecked(not checked)
            self.chk_clone_merge.blockSignals(False)
        if hasattr(self, 'cb_clone_split_mode'):
            self.cb_clone_split_mode.setEnabled(checked)
        if hasattr(self, 'cb_clone_naming'):
            self.cb_clone_naming.setEnabled(checked)
        if hasattr(self, 'clone_naming_row_widget'):
            self.clone_naming_row_widget.setVisible(checked)
        self.save_parent_workflows()

    def _on_prosody_preset_changed(self):
        if not hasattr(self, "cb_prosody_preset"):
            return
        mode = self.cb_prosody_preset.currentData()
        cfg = VIENEU_SAMPLING_PRESETS.get(mode)
        if not cfg:
            return
        self._applying_prosody_preset = True
        try:
            self.slider_temp.setValue(int(round(cfg["temperature"] * 100)))
            self.slider_top_p.setValue(int(round(cfg["top_p"] * 100)))
            self.slider_top_k.setValue(int(cfg["top_k"]))
            self.slider_rep_penalty.setValue(int(round(cfg["repetition_penalty"] * 100)))
        finally:
            self._applying_prosody_preset = False
        self.save_parent_workflows()


    def _resolve_clone_voice(self, voice_name: str):
        voices_dir = os.path.join("user_data", "vieneu", "voices")
        if is_preset_voice(voice_name):
            return voices_dir, make_preset_prompt_ref(voice_name), True
        voice_path = os.path.join(voices_dir, f"{voice_name}.pt")
        return voices_dir, voice_path, bool(voice_name and os.path.exists(voice_path))

    def _build_clone_synthesis_kwargs(self, voices_dir: str, voice_name: str) -> dict:
        """Build generation kwargs from VieNeu Sampling UI controls."""
        gen_config = VieNeuGenerationConfig(
            temperature=round(self.slider_temp.value() / 100.0, 2),
            top_p=round(self.slider_top_p.value() / 100.0, 2),
            top_k=int(self.slider_top_k.value()),
            repetition_penalty=round(self.slider_rep_penalty.value() / 100.0, 2),
            use_ref_codes=self.chk_use_ref_codes.isChecked() if hasattr(self, "chk_use_ref_codes") else True,
            denoise=self.chk_denoise.isChecked(),
            preprocess_prompt=self.chk_preprocess.isChecked(),
            postprocess_output=self.chk_postprocess.isChecked(),
        )

        lang = self.cb_lang.currentText()
        if lang == "Auto":
            lang = "Vietnamese"

        kwargs = {
            "language": lang,
            "generation_config": gen_config,
            "fast_transfer": self.chk_fast_transfer.isChecked() if hasattr(self, 'chk_fast_transfer') else True,
            "auto_qa": self.chk_auto_qa.isChecked() if hasattr(self, 'chk_auto_qa') else True,
        }

        speed_val = self.slider_speed.value() / 100.0
        if speed_val != 1.0:
            kwargs["speed"] = speed_val

        dur_val = self.slider_duration.value()
        if dur_val > 0:
            kwargs["duration"] = float(dur_val)

        instruct = self.txt_instruct.text().strip()
        if not instruct and not is_preset_voice(voice_name):
            meta_path = os.path.join(voices_dir, f"{voice_name}.json")
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta_info = json.load(f)
                        instruct = filter_clone_metadata_instruct(meta_info.get("instruct", ""))
                except Exception:
                    pass
        instruct = sanitize_instruct_input(instruct)
        if instruct:
            kwargs["instruct"] = instruct
        return kwargs

    def generate_clone(self):
        text = self.txt_synth_text.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Warning", "Vui lòng nhập văn bản cần đọc.")
            return

        voice_name = self.cb_created_voice.currentText().strip()
        voices_dir, voice_path, ok = self._resolve_clone_voice(voice_name)
        if not ok:
            QMessageBox.warning(
                self,
                "Warning",
                f"Không tìm thấy profile giọng '{voice_name}'.\n"
                "Hãy chọn giọng [Preset] VieNeu hoặc bấm '➕ Tạo mới' từ file .wav/.mp3 (3-8s)!",
            )
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối GPU' cho {self.workflow_name} trước khi tạo giọng.")
            return

        kwargs = self._build_clone_synthesis_kwargs(voices_dir, voice_name)

        self.set_controls_enabled(False)
        self.btn_stop.setEnabled(True)

        self.lbl_overall.setText("Generating VieNeu audio (Colab GPU 48kHz)...")
        self.progress_overall.setValue(5)
        self.status_updated.emit(self.workflow_id, "running", "Generating audio...")

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        split_files = self.chk_clone_split.isChecked() if hasattr(self, 'chk_clone_split') else False
        merge_master = self.chk_clone_merge.isChecked() if hasattr(self, 'chk_clone_merge') else True
        split_mode = (
            self.cb_clone_split_mode.currentData()
            if (hasattr(self, 'cb_clone_split_mode') and self.cb_clone_split_mode.currentData() in ("sentence", "line"))
            else "sentence"
        )
        naming_fmt = (
            "seq_name_turn"
            if (hasattr(self, 'cb_clone_naming') and self.cb_clone_naming.currentIndex() == 1)
            else "name_turn"
        )
        out_dir = self.txt_output_wav.text().strip() or self.default_output_dir

        self.synth_worker = SynthesisWorker(
            text,
            kwargs,
            colab_client=self.colab_client,
            voice_path=voice_path,
            split_files=split_files,
            merge_master=merge_master,
            output_dir=out_dir,
            naming_format=naming_fmt,
            voice_name=voice_name,
            split_mode=split_mode,
        )
        self.synth_worker.progress.connect(self.on_synth_progress)
        self.synth_worker.segment_done.connect(
            lambda seq, fp: self.log(f"✅ [Voice Clone] Câu {seq:02d} hoàn thành -> {os.path.basename(fp)}")
        )
        self.synth_worker.finished.connect(self.on_synth_finished)
        self.synth_worker.start()

    def stop_synth(self):
        if hasattr(self, 'synth_worker') and self.synth_worker.isRunning():
            if hasattr(self.synth_worker, 'stop'):
                self.synth_worker.stop()
            self.synth_worker.terminate()
            self.synth_worker.wait()
            self.on_synth_finished(np.array([]), 0, "Stopped by user")
        if getattr(self, 'is_queue_running', False):
            self.stop_queue()

    # ==============================================================================
    # BATCH SCRIPT QUEUE METHODS (.TXT BATCH PROCESSING)
    # ==============================================================================
    def add_queue_files(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn file kịch bản .txt vào hàng chờ",
            "",
            "Text Files (*.txt);;All Files (*)"
        )
        if not file_paths:
            return
        self._append_to_queue(file_paths)

    def add_queue_folder(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa file kịch bản .txt", "")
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
        self._append_to_queue(txt_files)

    def _append_to_queue(self, file_paths):
        added = 0
        existing_paths = {item["file_path"] for item in self.script_queue}
        for path in file_paths:
            if path in existing_paths:
                continue
            char_count = self._count_file_chars(path)
            self.script_queue.append({
                "file_path": path,
                "filename": os.path.basename(path),
                "char_count": char_count,
                "status": "pending",
                "error_msg": "",
                "out_file": ""
            })
            existing_paths.add(path)
            added += 1

        self.refresh_queue_table()
        if added > 0:
            self.log(f"📋 [Hàng Chờ] Đã thêm {added} file kịch bản vào hàng chờ ({len(self.script_queue)} tổng cộng).")
            self.save_parent_workflows()

    def _count_file_chars(self, file_path):
        try:
            for enc in ("utf-8", "utf-8-sig", "utf-16", "cp1258", "latin-1"):
                try:
                    with open(file_path, "r", encoding=enc) as f:
                        return len(f.read().strip())
                except (UnicodeDecodeError, UnicodeError):
                    continue
            return 0
        except Exception:
            return 0

    def _read_file_text(self, file_path):
        for enc in ("utf-8", "utf-8-sig", "utf-16", "cp1258", "latin-1"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    return f.read().strip()
            except (UnicodeDecodeError, UnicodeError):
                continue
        try:
            with open(file_path, "r", errors="ignore") as f:
                return f.read().strip()
        except Exception:
            return ""

    def remove_queue_selected(self):
        selected_rows = sorted(set(idx.row() for idx in self.tbl_queue.selectedIndexes()), reverse=True)
        if not selected_rows:
            return
        for r in selected_rows:
            if 0 <= r < len(self.script_queue):
                if self.is_queue_running and r == self.queue_current_index:
                    QMessageBox.warning(self, "Cảnh báo", "Không thể xóa kịch bản đang được xử lý!")
                    continue
                del self.script_queue[r]
        self.refresh_queue_table()
        self.save_parent_workflows()

    def clear_queue(self):
        if self.is_queue_running:
            reply = QMessageBox.question(
                self,
                "Xác nhận",
                "Hàng chờ đang chạy. Bạn có chắc muốn dừng và xóa toàn bộ hàng chờ không?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
            self.stop_queue()
        self.script_queue.clear()
        self.refresh_queue_table()
        self.save_parent_workflows()

    def on_queue_item_double_clicked(self, item):
        row = item.row()
        if 0 <= row < len(self.script_queue):
            file_path = self.script_queue[row]["file_path"]
            if os.path.exists(file_path):
                text = self._read_file_text(file_path)
                if text:
                    self.txt_synth_text.setPlainText(text)
                    self.log(f"👁️ [Hàng Chờ] Đã nạp nội dung '{os.path.basename(file_path)}' vào ô nhập văn bản để xem nhanh.")

    def refresh_queue_table(self):
        self.tbl_queue.setRowCount(len(self.script_queue))
        done_cnt = 0
        for i, item in enumerate(self.script_queue):
            stt_item = QTableWidgetItem(str(i + 1))
            stt_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_queue.setItem(i, 0, stt_item)

            fn_item = QTableWidgetItem(item["filename"])
            fn_item.setToolTip(item["file_path"])
            self.tbl_queue.setItem(i, 1, fn_item)

            chars_str = f"{item['char_count']:,}" if item["char_count"] > 0 else "0"
            char_item = QTableWidgetItem(chars_str)
            char_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_queue.setItem(i, 2, char_item)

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
            self.tbl_queue.setItem(i, 3, status_item)

        total = len(self.script_queue)
        if total == 0:
            self.lbl_queue_status.setText("Hàng chờ: 0 kịch bản")
        else:
            self.lbl_queue_status.setText(f"Tiến độ: {done_cnt}/{total} ({int(done_cnt / total * 100) if total else 0}%)")

    def start_queue(self):
        if not self.script_queue:
            QMessageBox.information(self, "Thông báo", "Hàng chờ đang rỗng! Vui lòng bấm '➕ Thêm File (.txt)' hoặc '📁 Thêm Thư Mục' để thêm kịch bản.")
            return

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối GPU' cho {self.workflow_name} trước khi chạy hàng chờ.")
            return

        voice_name = self.cb_created_voice.currentText().strip()
        _, _, ok = self._resolve_clone_voice(voice_name)
        if not ok:
            QMessageBox.warning(
                self,
                "Cảnh báo",
                f"Không tìm thấy profile giọng '{voice_name}'.\n"
                "Hãy chọn một giọng [Preset] VieNeu hoặc tạo giọng Clone mới!",
            )
            return

        pending_items = [it for it in self.script_queue if it["status"] != "done"]
        if not pending_items:
            reply = QMessageBox.question(
                self,
                "Khởi động lại",
                "Tất cả kịch bản trong hàng chờ đã hoàn thành. Bạn có muốn đặt lại trạng thái và chạy lại từ đầu không?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                for it in self.script_queue:
                    it["status"] = "pending"
                    it["error_msg"] = ""
                self.refresh_queue_table()
            else:
                return

        self.is_queue_running = True
        self.set_controls_enabled(False)
        self.btn_stop_queue.setEnabled(True)
        self.log(f"🚀 [Hàng Chờ] Bắt đầu xử lý hàng chờ kịch bản ({len(self.script_queue)} file)...")
        self.process_next_queue_item()

    def process_next_queue_item(self):
        if not self.is_queue_running:
            self._on_queue_finished_all(stopped=True)
            return

        next_idx = -1
        for idx, item in enumerate(self.script_queue):
            if item["status"] == "pending":
                next_idx = idx
                break

        if next_idx == -1:
            self._on_queue_finished_all(stopped=False)
            return

        self.queue_current_index = next_idx
        item = self.script_queue[next_idx]
        item["status"] = "running"
        self.refresh_queue_table()

        text = self._read_file_text(item["file_path"])
        if not text:
            item["status"] = "error"
            item["error_msg"] = "File rỗng hoặc không đọc được nội dung."
            self.log(f"⚠️ [Hàng Chờ] File '{item['filename']}' rỗng, tự động bỏ qua sang file kế tiếp.")
            self.refresh_queue_table()
            QTimer.singleShot(200, self.process_next_queue_item)
            return

        voice_name = self.cb_created_voice.currentText().strip()
        voices_dir, voice_path, _ = self._resolve_clone_voice(voice_name)
        kwargs = self._build_clone_synthesis_kwargs(voices_dir, voice_name)

        self.lbl_overall.setText(f"Queue [{next_idx + 1}/{len(self.script_queue)}]: {item['filename']}...")
        self.progress_overall.setValue(5)
        self.status_updated.emit(self.workflow_id, "running", f"Queue {next_idx + 1}/{len(self.script_queue)}")

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        split_files = self.chk_clone_split.isChecked() if hasattr(self, 'chk_clone_split') else False
        merge_master = self.chk_clone_merge.isChecked() if hasattr(self, 'chk_clone_merge') else True
        split_mode = (
            self.cb_clone_split_mode.currentData()
            if (hasattr(self, 'cb_clone_split_mode') and self.cb_clone_split_mode.currentData() in ("sentence", "line"))
            else "sentence"
        )
        naming_fmt = (
            "seq_name_turn"
            if (hasattr(self, 'cb_clone_naming') and self.cb_clone_naming.currentIndex() == 1)
            else "name_turn"
        )
        out_folder = self.txt_output_wav.text().strip() or self.default_output_dir
        base_name = os.path.splitext(item["filename"])[0]
        split_out_dir = os.path.join(out_folder, base_name) if split_files else out_folder

        self.queue_worker = SynthesisWorker(
            text,
            kwargs,
            colab_client=self.colab_client,
            voice_path=voice_path,
            split_files=split_files,
            merge_master=merge_master,
            output_dir=split_out_dir,
            naming_format=naming_fmt,
            voice_name=voice_name,
            split_mode=split_mode,
        )
        self.queue_worker.progress.connect(self.on_synth_progress)
        self.queue_worker.segment_done.connect(
            lambda seq, fp: self.log(f"✅ [Hàng Chờ Clone] Câu {seq:02d} -> {os.path.basename(fp)}")
        )
        self.queue_worker.finished.connect(self.on_queue_item_finished)
        self.queue_worker.start()

    def on_queue_item_finished(self, waveform, sr, error):
        self.elapsed_timer.stop()
        if self.queue_current_index < 0 or self.queue_current_index >= len(self.script_queue):
            return

        item = self.script_queue[self.queue_current_index]
        if error:
            item["status"] = "error"
            item["error_msg"] = str(error)
            self.log(f"❌ [Hàng Chờ] Lỗi kịch bản '{item['filename']}': {error}")
        else:
            out_folder = self.txt_output_wav.text().strip() or self.default_output_dir
            base_name = os.path.splitext(item["filename"])[0]
            out_file = os.path.join(out_folder, f"{base_name}.wav")
            gen_files = getattr(self.queue_worker, "generated_files", []) if hasattr(self, "queue_worker") else []
            qa_warnings = getattr(self.queue_worker, "qa_warnings", []) if hasattr(self, "queue_worker") else []
            if qa_warnings:
                warn_items_str = ", ".join(
                    f"#{w['seq']} ({','.join(w.get('reasons', [])[:2])})"
                    for w in qa_warnings[:10]
                )
                self.log(f"⚠️ [Auto-QA · {item['filename']}] Còn {len(qa_warnings)} câu nên nghe lại: {warn_items_str}")
            elif gen_files and (hasattr(self, "chk_auto_qa") and self.chk_auto_qa.isChecked()):
                self.log(f"🛡️ [Auto-QA · {item['filename']}] 100% ({len(gen_files)}/{len(gen_files)}) câu đã đạt kiểm duyệt sạch!")
            try:
                os.makedirs(out_folder, exist_ok=True)
                if len(waveform) > 0:
                    sf.write(out_file, waveform, sr)
                    item["out_file"] = out_file
                    self.last_output_path = out_file
                elif gen_files:
                    item["out_file"] = gen_files[0]
                    self.last_output_path = gen_files[0]
                item["status"] = "done"
                if gen_files and len(waveform) > 0:
                    self.log(f"✅ [Hàng Chờ] Hoàn tất ({self.queue_current_index + 1}/{len(self.script_queue)}): '{item['filename']}' -> {len(gen_files)} file lẻ + '{os.path.basename(out_file)}'")
                elif gen_files:
                    self.log(f"✅ [Hàng Chờ] Hoàn tất ({self.queue_current_index + 1}/{len(self.script_queue)}): '{item['filename']}' -> Đã tách {len(gen_files)} file voice lẻ")
                else:
                    self.log(f"✅ [Hàng Chờ] Hoàn tất ({self.queue_current_index + 1}/{len(self.script_queue)}): '{item['filename']}' -> '{os.path.basename(out_file)}'")
            except Exception as e:
                item["status"] = "error"
                item["error_msg"] = f"Lỗi lưu file: {e}"
                self.log(f"❌ [Hàng Chờ] Lỗi ghi file '{out_file}': {e}")

        try:
            if hasattr(self, 'colab_client') and self.colab_client.is_configured():
                self.colab_client.purge_cache()
        except Exception:
            pass

        self.refresh_queue_table()

        if self.is_queue_running:
            QTimer.singleShot(800, self.process_next_queue_item)

    def stop_queue(self):
        self.is_queue_running = False
        if hasattr(self, 'queue_worker') and self.queue_worker.isRunning():
            self.queue_worker.terminate()
            self.queue_worker.wait()

        if 0 <= self.queue_current_index < len(self.script_queue):
            curr_item = self.script_queue[self.queue_current_index]
            if curr_item["status"] == "running":
                curr_item["status"] = "pending"
                curr_item["error_msg"] = "Đã dừng bởi người dùng"
            self.refresh_queue_table()

        self._on_queue_finished_all(stopped=True)
        self.log("⏹️ [Hàng Chờ] Đã dừng xử lý hàng chờ kịch bản.")

    def _on_queue_finished_all(self, stopped=False):
        self.is_queue_running = False
        self.queue_current_index = -1
        self.elapsed_timer.stop()

        self.set_controls_enabled(True)

        self.lbl_overall.setText("Overall: Idle")
        self.lbl_overall_val.setText("0%")
        self.progress_overall.setValue(0)
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if not stopped and self.script_queue:
            done_cnt = sum(1 for it in self.script_queue if it["status"] == "done")
            total = len(self.script_queue)
            QMessageBox.information(
                self.window(),
                f"🎉 Hoàn Thành Hàng Chờ · {self.workflow_name}",
                f"[{self.workflow_name}] Đã xử lý xong hàng chờ kịch bản!\n\n"
                f"📊 Kết quả: {done_cnt}/{total} kịch bản thành công.\n"
                f"📁 File audio đã được lưu tại thư mục:\n{self.txt_output_wav.text()}"
            )

    def create_voice(self):
        voice_name = self.txt_voice_name.text().strip()
        if not voice_name:
            QMessageBox.warning(self, "Warning", "Vui lòng nhập tên Voice Name.")
            return

        ref_audio = self.txt_ref_audio.text().strip()
        if not ref_audio or not os.path.exists(ref_audio):
            QMessageBox.warning(self, "Warning", "Vui lòng chọn file âm thanh mẫu hợp lệ.")
            return

        ref_text = self.txt_ref_text.toPlainText()

        if not self.colab_client.is_configured():
            QMessageBox.warning(self, "Chưa kết nối Colab", f"Vui lòng dán link Cloudflare Colab và bấm 'Kết nối GPU' cho {self.workflow_name} trước khi tạo voice.")
            return

        self.btn_create_voice.setEnabled(False)
        self.btn_stop_create.setEnabled(True)

        self.start_time = time.time()
        self.elapsed_timer.start(1000)

        self.fake_progress_val = 20
        self.progress_overall.setValue(self.fake_progress_val)
        self.lbl_overall_val.setText(f"{self.fake_progress_val}%")
        self.lbl_overall.setText("Overall: Extracting VieNeu 48kHz voice (Colab GPU)...")
        self.status_updated.emit(self.workflow_id, "running", "Creating voice...")
        self.fake_progress_timer.start(800)

        self.voice_worker = VoiceCreateWorker(
            ref_audio,
            ref_text,
            voice_name,
            colab_client=self.colab_client
        )
        self.voice_worker.finished.connect(self.on_voice_created)
        self.voice_worker.start()

    def stop_create_voice(self):
        if hasattr(self, 'voice_worker') and self.voice_worker.isRunning():
            self.voice_worker.terminate()
            self.voice_worker.wait()
            self.on_voice_created("", "Stopped by user")

    def on_voice_created(self, voice_name, error):
        self.fake_progress_timer.stop()
        self.elapsed_timer.stop()
        self.btn_create_voice.setEnabled(True)
        self.btn_stop_create.setEnabled(False)
        self.progress_overall.setValue(100)
        self.lbl_overall_val.setText("100%")
        self.lbl_overall.setText("Overall: Idle")
        self.status_updated.emit(self.workflow_id, "connected" if self.colab_client.is_configured() else "idle", "")

        if error:
            self.log(f"Lỗi tạo voice profile: {error}")
            QMessageBox.critical(self, "Error", f"Lỗi tạo voice profile:\n{error}")
        else:
            self.log(f"Đã tạo thành công voice profile '{voice_name}'!")
            self.refresh_created_voices(newly_created_voice=voice_name)
            QMessageBox.information(self, "Success", f"Đã trích xuất và lưu giọng mẫu VieNeu thành công: {voice_name}")
