"""
System Settings Dialog for VieNeu-TTS v3 Turbo Enhanced Studio
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox,
    QFormLayout, QSlider, QPushButton, QDoubleSpinBox, QSpinBox, QLineEdit
)
from PySide6.QtCore import Qt
from vieneu_studio.gui.styles import get_theme_tokens


class SettingsDialog(QDialog):
    def __init__(self, current_config: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️ Cài Đặt Hệ Thống · VieNeu-TTS v3 Turbo Studio")
        self.resize(580, 490)
        self.config = dict(current_config) if current_config else {}

        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(22, 20, 22, 20)
        t = get_theme_tokens()

        title_lbl = QLabel("⚙️ CÀI ĐẶT MẶC ĐỊNH · VIENEU-TTS V3 TURBO STUDIO")
        title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {t['accent_text']};")
        layout.addWidget(title_lbl)

        desc_lbl = QLabel(
            "Cấu hình thông số mặc định cho Workflow mới và bộ trích xuất giọng nói 48kHz.<br>"
            f"<span style='color: {t['text_muted']};'>Lưu ý: Không ghi đè lên các Workflow đã tạo từ trước của bạn.</span>"
        )
        desc_lbl.setStyleSheet(f"font-size: 12px; color: {t['text_secondary']}; margin-bottom: 4px;")
        desc_lbl.setWordWrap(True)
        layout.addWidget(desc_lbl)

        grp_box = QGroupBox("Thông số Sampling VieNeu-TTS v3 Turbo mặc định")
        grp_layout = QFormLayout(grp_box)
        grp_layout.setSpacing(12)
        grp_layout.setContentsMargins(14, 16, 14, 16)

        cur_temp = float(self.config.get("temperature", 0.80))
        self.spin_def_temp = QDoubleSpinBox()
        self.spin_def_temp.setRange(0.10, 1.50)
        self.spin_def_temp.setSingleStep(0.05)
        self.spin_def_temp.setValue(cur_temp)
        grp_layout.addRow("Temperature (Độ biểu cảm):", self.spin_def_temp)

        cur_top_p = float(self.config.get("top_p", 0.95))
        self.spin_def_top_p = QDoubleSpinBox()
        self.spin_def_top_p.setRange(0.10, 1.00)
        self.spin_def_top_p.setSingleStep(0.02)
        self.spin_def_top_p.setValue(cur_top_p)
        grp_layout.addRow("Top-P (Nucleus):", self.spin_def_top_p)

        cur_top_k = int(self.config.get("top_k", 25))
        self.spin_def_top_k = QSpinBox()
        self.spin_def_top_k.setRange(1, 100)
        self.spin_def_top_k.setValue(cur_top_k)
        grp_layout.addRow("Top-K:", self.spin_def_top_k)

        cur_rep = float(self.config.get("repetition_penalty", 1.20))
        self.spin_def_rep = QDoubleSpinBox()
        self.spin_def_rep.setRange(1.00, 2.00)
        self.spin_def_rep.setSingleStep(0.02)
        self.spin_def_rep.setValue(cur_rep)
        grp_layout.addRow("Repetition Penalty (Chống lặp):", self.spin_def_rep)

        cur_step = int(self.config.get("default_steps", 30))
        self.slider_def_steps = QSlider(Qt.Horizontal)
        self.slider_def_steps.setRange(4, 64)
        self.slider_def_steps.setValue(cur_step)
        self.lbl_step_val = QLabel(str(cur_step))
        self.lbl_step_val.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {t['purple_text']}; min-width: 35px;")
        self.slider_def_steps.valueChanged.connect(lambda v: self.lbl_step_val.setText(str(v)))
        h_step = QHBoxLayout()
        h_step.addWidget(self.slider_def_steps, stretch=1)
        h_step.addWidget(self.lbl_step_val)
        grp_layout.addRow("Legacy Step (Tương thích):", h_step)

        layout.addWidget(grp_box)

        hf_box = QGroupBox("🔑 Hugging Face Access Token (Tự chèn khi Copy Colab / Kaggle)")
        hf_layout = QFormLayout(hf_box)
        hf_layout.setSpacing(10)
        hf_layout.setContentsMargins(14, 14, 14, 14)

        self.txt_hf_token = QLineEdit()
        self.txt_hf_token.setEchoMode(QLineEdit.PasswordEchoOnEdit)
        self.txt_hf_token.setPlaceholderText("Dán mã hf_... (lưu cục bộ, tự chèn vào nút Copy Colab / Kaggle)")
        self.txt_hf_token.setText(str(self.config.get("hf_token") or ""))
        self.btn_toggle_hf_vis = QPushButton("👁️ Hiện")
        self.btn_toggle_hf_vis.setProperty("class", "btnSecondary")
        self.btn_toggle_hf_vis.setCheckable(True)
        self.btn_toggle_hf_vis.toggled.connect(self._toggle_hf_token_visibility)
        hf_row = QHBoxLayout()
        hf_row.setSpacing(6)
        hf_row.addWidget(self.txt_hf_token, stretch=1)
        hf_row.addWidget(self.btn_toggle_hf_vis)
        hf_layout.addRow("HF_TOKEN (Read):", hf_row)

        hf_hint = QLabel(
            f"<span style='color: {t['text_muted']}; font-size: 11px;'>"
            "Token chỉ lưu ở máy bạn (không đẩy lên GitHub). Khi bấm <b>Copy Colab</b> hoặc <b>Copy Kaggle</b>, "
            "ứng dụng sẽ tự điền sẵn <code>HF_TOKEN</code> này vào code.</span>"
        )
        hf_hint.setWordWrap(True)
        hf_layout.addRow(hf_hint)
        layout.addWidget(hf_box)
        layout.addStretch()

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        btn_cancel = QPushButton("Hủy bỏ")
        btn_cancel.setProperty("class", "btnSecondary")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(btn_cancel)

        btn_save = QPushButton("💾 Lưu Cài Đặt")
        btn_save.setProperty("class", "btnPrimaryAction")
        btn_save.clicked.connect(self.save_and_accept)
        btn_layout.addWidget(btn_save)

        layout.addLayout(btn_layout)

    def _toggle_hf_token_visibility(self, checked: bool):
        if checked:
            self.txt_hf_token.setEchoMode(QLineEdit.Normal)
            self.btn_toggle_hf_vis.setText("🙈 Ẩn")
        else:
            self.txt_hf_token.setEchoMode(QLineEdit.PasswordEchoOnEdit)
            self.btn_toggle_hf_vis.setText("👁️ Hiện")

    def save_and_accept(self):
        self.config["hf_token"] = self.txt_hf_token.text().strip()
        self.config["temperature"] = round(self.spin_def_temp.value(), 2)
        self.config["top_p"] = round(self.spin_def_top_p.value(), 2)
        self.config["top_k"] = int(self.spin_def_top_k.value())
        self.config["repetition_penalty"] = round(self.spin_def_rep.value(), 2)
        self.config["default_steps"] = self.slider_def_steps.value()
        self.accept()

    def get_config(self):
        return self.config
