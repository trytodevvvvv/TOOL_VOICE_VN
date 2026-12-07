"""
About, Hugging Face Unlock Guide and Colab/Kaggle Code Dialog for VieNeu-TTS v3 Turbo
"""
import os
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QTabWidget,
    QWidget, QTextEdit, QPlainTextEdit, QPushButton,
    QApplication, QMessageBox
)
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from vieneu_studio.gui.styles import get_theme_tokens
from vieneu_studio.utils.colab_client import inject_hf_token_into_script


def _get_colab_script() -> str:
    cur = os.path.abspath(os.path.dirname(__file__))
    for _ in range(4):
        candidate = os.path.join(cur, "colab", "colab_run_script.py")
        if os.path.exists(candidate):
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except Exception:
                pass
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return ""


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📖 Hướng Dẫn Hugging Face, Colab & Kaggle · VieNeu-TTS v3 Turbo")
        self.resize(800, 620)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        t = get_theme_tokens()

        title_lbl = QLabel(f"🎙️ VIENEU-TTS V3 TURBO ENHANCED · <span style='color: {t['purple_text']};'>HƯỚNG DẪN & CODE GPU</span>")
        title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {t['accent_text']}; margin-bottom: 2px;")
        layout.addWidget(title_lbl)

        author_lbl = QLabel(
            "<b>Tác giả:</b> Đặng Bảo Hưng &nbsp;|&nbsp; <b>Hotline/Zalo:</b> 0338484668<br>"
            "<b>Model lõi:</b> blaze-voice-ai/vienue-v3-turbo-enhanced (48kHz Việt-Anh · Dự phòng: pnnbao-ump/VieNeu-TTS-v3-Turbo)"
        )
        author_lbl.setStyleSheet(f"font-size: 12px; color: {t['text_muted']}; margin-bottom: 6px;")
        layout.addWidget(author_lbl)

        tabs = QTabWidget()

        tab_guide = QWidget()
        guide_layout = QVBoxLayout(tab_guide)
        txt_guide = QTextEdit()
        txt_guide.setReadOnly(True)
        txt_guide.setStyleSheet(f"""
            QTextEdit {{
                background-color: {t['surface_code']};
                color: {t['text_primary']};
                border: 1px solid {t['border']};
                border-radius: 8px;
                padding: 12px;
                font-size: 13px;
                line-height: 1.6;
            }}
        """)
        txt_guide.setHtml(f"""
            <div style="color: {t['text_primary']}; font-family: Segoe UI, sans-serif;">
                <p><b style="color: {t['accent_text']};">VieNeu-TTS v3 Turbo Enhanced Studio</b> chạy model tiếng Việt + song ngữ Anh-Việt <b>48.000 Hz</b> trên <b>Google Colab GPU / Kaggle T4x2</b> hoàn toàn miễn phí!</p>

                <h3 style="color: {t['warn_text']}; margin-top: 10px; margin-bottom: 6px;">🔐 BƯỚC 1: MỞ KHÓA MODEL TRÊN HUGGING FACE (CHỈ LÀM 1 LẦN · 30 GIÂY)</h3>
                <ol style="line-height: 1.75; color: {t['text_secondary']};">
                    <li>Đăng nhập tài khoản Hugging Face của bạn tại <b>https://huggingface.co</b>.</li>
                    <li>Mở trang model: <code style="background-color: {t['indigo_bg']}; color: {t['indigo_text']}; padding: 2px 6px; border-radius: 4px;">https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced</code> và bấm nút <b>"Agree and access repository"</b> (chỉ bấm 1 lần duy nhất).</li>
                    <li>Vào <b>Settings → Access Tokens</b> (<code style="background-color: {t['indigo_bg']}; color: {t['indigo_text']}; padding: 2px 6px; border-radius: 4px;">https://huggingface.co/settings/tokens</code>) → bấm <b>Create new token</b> → chọn quyền <b>Read</b> → đặt tên bất kỳ → Copy chuỗi <code style="background-color: {t['indigo_bg']}; color: {t['indigo_text']}; padding: 2px 6px; border-radius: 4px;">hf_...</code>.</li>
                </ol>

                <h3 style="color: {t['purple_text']}; margin-top: 12px; margin-bottom: 6px;">🚀 BƯỚC 2: CHẠY COLAB / KAGGLE & KẾT NỐI VÀO TOOL</h3>
                <ol style="line-height: 1.75; color: {t['text_secondary']};">
                    <li>Mở file <code style="background-color: {t['indigo_bg']}; color: {t['indigo_text']}; padding: 2px 6px; border-radius: 4px;">colab/VieNeu_Colab_Server.ipynb</code> (hoặc bấm nút <b>📋 Copy Colab</b> / <b>📋 Copy Kaggle</b> rồi dán vào ô code mới).</li>
                    <li>Dán token <code style="background-color: {t['indigo_bg']}; color: {t['indigo_text']}; padding: 2px 6px; border-radius: 4px;">hf_...</code> vào biến <b>HF_TOKEN</b> ngay đầu ô code (hoặc lưu vào Colab Secrets tên <b>HF_TOKEN</b>).</li>
                    <li>Chọn Runtime GPU (T4 / L4 / A100) → bấm <b>Run All</b> (Ctrl+F9). Đợi 1–2 phút sẽ hiện link:
                        <br><b style="color: {t['success_text']}; font-size: 13px;">👉 DÁN LINK NÀY VÀO TOOL DESKTOP: https://xxxx-xxxx.trycloudflare.com</b>
                    </li>
                    <li>Chọn một trong <b>23+ giọng [Preset] VieNeu</b> sẵn có hoặc dùng <b>Tạo Giọng Mới</b> để clone từ file .wav/.mp3 mẫu 3–8 giây!</li>
                </ol>
            </div>
        """)
        guide_layout.addWidget(txt_guide)
        tabs.addTab(tab_guide, "📖 Hướng Dẫn Hugging Face & Colab")

        tab_code = QWidget()
        code_layout = QVBoxLayout(tab_code)
        lbl_code_desc = QLabel("💡 Sao chép toàn bộ mã nguồn dưới đây và dán vào 1 ô code trên Google Colab rồi bấm Run:")
        lbl_code_desc.setStyleSheet(f"color: {t['warn_text']}; font-weight: 600; font-size: 12px; margin-bottom: 4px;")
        code_layout.addWidget(lbl_code_desc)

        txt_colab_code = QPlainTextEdit()
        txt_colab_code.setPlainText(inject_hf_token_into_script(_get_colab_script()).strip())
        txt_colab_code.setReadOnly(True)
        txt_colab_code.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        txt_colab_code.setStyleSheet(f"""
            QPlainTextEdit {{
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 12px;
                background-color: {t['surface_code']};
                color: {t['code_fg']};
                border: 1px solid {t['border']};
                border-radius: 8px;
                padding: 10px;
            }}
        """)
        code_layout.addWidget(txt_colab_code)

        self.btn_copy_code = QPushButton("📋 Sao Chép Toàn Bộ Mã Nguồn Colab (Copy Code)")
        self.btn_copy_code.setProperty("class", "btnPrimaryAction")
        self.btn_copy_code.clicked.connect(self.copy_colab_code)
        code_layout.addWidget(self.btn_copy_code)
        tabs.addTab(tab_code, "💻 Mã Nguồn Chạy Colab")

        layout.addWidget(tabs)

        btn_layout = QHBoxLayout()
        btn_open_folder = QPushButton("📂 Mở thư mục File Colab (.ipynb)")
        btn_open_folder.clicked.connect(self.open_colab_folder)
        btn_open_web = QPushButton("🌐 Mở Google Colab")
        btn_open_web.clicked.connect(self.open_colab_web)
        btn_hf = QPushButton("🤗 Mở Trang Model HF")
        btn_hf.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced")))
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)

        btn_layout.addWidget(btn_open_folder)
        btn_layout.addWidget(btn_open_web)
        btn_layout.addWidget(btn_hf)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)

    def copy_colab_code(self):
        clipboard = QApplication.clipboard()
        clipboard.setText(inject_hf_token_into_script(_get_colab_script()).strip())
        if hasattr(self, 'btn_copy_code'):
            self.btn_copy_code.setText("✅ Đã sao chép vào bộ nhớ tạm!")
            QTimer.singleShot(2500, lambda: self.btn_copy_code.setText("📋 Sao Chép Toàn Bộ Mã Nguồn Colab (Copy Code)"))

    def open_colab_folder(self):
        cur = os.path.abspath(os.path.dirname(__file__))
        for _ in range(4):
            candidate = os.path.join(cur, "colab")
            if os.path.exists(candidate):
                QDesktopServices.openUrl(QUrl.fromLocalFile(candidate))
                return
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        QMessageBox.information(self, "Thông báo", "Không tìm thấy thư mục colab.")

    def open_colab_web(self):
        QDesktopServices.openUrl(QUrl("https://colab.research.google.com/"))
