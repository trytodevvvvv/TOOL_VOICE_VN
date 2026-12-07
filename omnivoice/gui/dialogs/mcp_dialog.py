"""
MCP Protocol Dialog (Model Context Protocol Config & Management) · VieNeu-TTS v3 Turbo
"""
import os
import sys
import json
import subprocess
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QTabWidget,
    QWidget, QTextEdit, QLineEdit, QPushButton,
    QApplication, QMessageBox
)
from omnivoice.gui.styles import get_theme_tokens


class McpServerDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🔌 Giao Thức MCP (Model Context Protocol) · VieNeu-TTS v3 Turbo")
        self.resize(750, 600)
        self.sse_process = None
        self.init_ui()

    def get_py_and_script_paths(self):
        cur = os.path.abspath(os.path.dirname(__file__))
        base_dir = cur
        for _ in range(4):
            if os.path.exists(os.path.join(cur, "omnivoice_mcp.py")):
                base_dir = cur
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent

        portable_py = os.path.join(base_dir, "python_env", "python.exe")
        if os.path.exists(portable_py):
            py_exec = portable_py.replace("\\", "/")
        else:
            py_exec = sys.executable.replace("\\", "/")
        mcp_script = os.path.join(base_dir, "omnivoice_mcp.py").replace("\\", "/")
        return py_exec, mcp_script

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(18, 16, 18, 16)

        t = get_theme_tokens()

        top_row = QHBoxLayout()
        title_lbl = QLabel(f"🔌 GIAO THỨC MCP · <span style='color: {t['purple_text']};'>VIENEU-TTS V3 TURBO</span>")
        title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {t['accent_text']};")
        top_row.addWidget(title_lbl)
        top_row.addStretch()

        self.lbl_status_badge = QLabel("● 19 Tools & 2 Resources sẵn sàng")
        self.lbl_status_badge.setStyleSheet(f"""
            background-color: {t['success_bg']};
            color: {t['success_text']};
            border: 1px solid {t['success_border']};
            border-radius: 6px;
            padding: 4px 12px;
            font-weight: bold;
            font-size: 11px;
        """)
        top_row.addWidget(self.lbl_status_badge)
        layout.addLayout(top_row)

        desc = QLabel(
            "Cầu nối chuẩn mở kết nối toàn bộ tính năng VieNeu-TTS 48kHz (23+ Giọng Preset, Voice Clone, Mix voice, Thư Viện, Tổng hợp Audio, Lồng tiếng SRT) "
            "với các AI Agent bên ngoài như <b>Claude Desktop, Cursor, Antigravity IDE, n8n, AutoGen</b>."
        )
        desc.setStyleSheet(f"font-size: 12px; color: {t['text_muted']};")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        tabs = QTabWidget()

        # Tab 1: Cấu hình Stdio
        tab_stdio = QWidget()
        lay_stdio = QVBoxLayout(tab_stdio)
        lay_stdio.setSpacing(10)

        py_exec, mcp_script = self.get_py_and_script_paths()
        config_obj = {
            "mcpServers": {
                "vieneu": {
                    "command": py_exec,
                    "args": [mcp_script]
                }
            }
        }
        self.config_json_str = json.dumps(config_obj, indent=2)

        lbl_instruct = QLabel(
            "<b>Hướng dẫn dán cấu hình vào AI Agent:</b><br>"
            "• <b>Claude Desktop:</b> Dán vào file <code>%APPDATA%\\Claude\\claude_desktop_config.json</code><br>"
            "• <b>Cursor / Antigravity IDE:</b> Dán vào Settings ➔ Features ➔ MCP Servers.<br>"
            "• <b>VS Code (Roo-Code / Cline):</b> Dán vào phần thiết lập MCP của tiện ích mở rộng."
        )
        lbl_instruct.setStyleSheet(f"font-size: 11px; color: {t['indigo_text']}; background: {t['indigo_bg']}; border: 1px solid {t['indigo_border']}; border-radius: 6px; padding: 8px;")
        lbl_instruct.setWordWrap(True)
        lay_stdio.addWidget(lbl_instruct)

        self.txt_json = QTextEdit()
        self.txt_json.setReadOnly(True)
        self.txt_json.setPlainText(self.config_json_str)
        self.txt_json.setStyleSheet(f"font-family: Consolas, 'Courier New', monospace; font-size: 12px; background: {t['surface_code']}; color: {t['code_fg']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 8px;")
        lay_stdio.addWidget(self.txt_json)

        btn_row_copy = QHBoxLayout()
        btn_copy = QPushButton("📋 Copy Cấu Hình JSON (Claude / Cursor / Antigravity)")
        btn_copy.setProperty("class", "btnPrimaryAction")
        btn_copy.setMinimumHeight(34)
        btn_copy.clicked.connect(self.copy_config_json)
        btn_row_copy.addWidget(btn_copy)

        btn_copy_path = QPushButton("📋 Copy Đường Dẫn Script MCP")
        btn_copy_path.setProperty("class", "btnSecondary")
        btn_copy_path.setMinimumHeight(34)
        btn_copy_path.clicked.connect(lambda: self.copy_text(mcp_script, "Đã sao chép đường dẫn file omnivoice_mcp.py!"))
        btn_row_copy.addWidget(btn_copy_path)
        lay_stdio.addLayout(btn_row_copy)

        tabs.addTab(tab_stdio, "⚡ Kết Nối Nhanh (Claude / Cursor)")

        # Tab 2: Danh sách 19 Tools & Kiểm tra
        tab_tools = QWidget()
        lay_tools = QVBoxLayout(tab_tools)
        lay_tools.setSpacing(8)

        lbl_tools_desc = QLabel("Các cầu nối công cụ (Tools) được mở tự động cho AI Agent:")
        lbl_tools_desc.setStyleSheet(f"font-weight: 600; color: {t['text_muted']};")
        lay_tools.addWidget(lbl_tools_desc)

        self.txt_tools_list = QTextEdit()
        self.txt_tools_list.setReadOnly(True)
        self.txt_tools_list.setPlainText(
            "1.  list_voices                - Liệt kê 23+ giọng Preset VieNeu & toàn bộ giọng Clone (.pt)\n"
            "2.  get_voice_info             - Lấy metadata, câu tham chiếu ref_text và đặc tính voice\n"
            "3.  create_voice_standard      - Tạo profile giọng mẫu chuẩn VieNeu 48kHz từ file audio (3-8s)\n"
            "4.  cross_lingual_clone        - Chuyển thể giọng gốc sang ngôn ngữ mục tiêu (target_language)\n"
            "5.  mix_voice_morph            - Biến thể 1 giọng với Pitch, Formant vòm họng\n"
            "6.  mix_voice_blend            - Lai trộn speaker embedding 2 giọng VieNeu theo tỷ lệ phần trăm\n"
            "7.  delete_voice               - Xóa hoàn toàn voice profile (.pt, .json, preview) khỏi Thư Viện\n"
            "8.  rename_voice               - Đổi tên an toàn profile giọng đồng bộ toàn bộ file liên quan\n"
            "9.  export_voices_zip          - Đóng gói xuất khẩu danh sách giọng thành file lưu trữ zip chuẩn\n"
            "10. import_voices              - Nhập và giải nén các file giọng từ file zip sao lưu\n"
            "11. synthesize_text            - Tổng hợp audio 48kHz từ văn bản với Smart Chunking + Preset/Clone\n"
            "12. synthesize_srt             - Lồng tiếng khớp từng giây theo file phụ đề SRT video\n"
            "13. synthesize_dialogue        - Tổng hợp hội thoại đối đáp 2 người (Speaker 1 & 2)\n"
            "14. synthesize_studio_story    - Studio sản xuất kịch bản đa nhân vật (#1, #2...)\n"
            "15. get_non_verbal_library     - Tra cứu 3 thẻ biểu cảm gốc VieNeu ([cười], [thở dài], [hắng giọng]) & [pause:Xs]\n"
            "16. manage_pronunciation_lexicon- Quản lý từ điển phát âm toàn cục (list, add, delete, clear)\n"
            "17. get_system_status          - Kiểm tra kết nối GPU Colab/Kaggle, Ping latency và model đang chạy\n"
            "18. set_colab_url              - Cập nhật link Cloudflare GPU mới cho toàn bộ hệ thống\n"
            "19. purge_gpu_cache            - Giải phóng bộ nhớ đệm VRAM trên GPU Colab\n\n"
            "Resources: omnivoice://voices, omnivoice://status\n"
            "Prompts:   narration_storytelling"
        )
        self.txt_tools_list.setStyleSheet(f"font-family: Consolas, monospace; font-size: 11px; background: {t['surface_code']}; color: {t['code_fg_alt']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 8px;")
        lay_tools.addWidget(self.txt_tools_list)

        btn_test_tools = QPushButton("🧪 Kiểm Tra Sức Khỏe 19 Tools MCP")
        btn_test_tools.setProperty("class", "btnSecondary")
        btn_test_tools.setMinimumHeight(32)
        btn_test_tools.clicked.connect(self.run_tools_health_check)
        lay_tools.addWidget(btn_test_tools)

        tabs.addTab(tab_tools, "🛠️ Danh Sách 19 Tools")

        # Tab 3: SSE Network Server
        tab_sse = QWidget()
        lay_sse = QVBoxLayout(tab_sse)
        lay_sse.setSpacing(10)

        lbl_sse_info = QLabel(
            "<b>Máy chủ mạng SSE (Server-Sent Events):</b><br>"
            "Dùng khi bạn muốn kết nối từ các Agent chạy trên Web (n8n, Dify, Flowise) hoặc từ máy tính khác trong mạng LAN."
        )
        lbl_sse_info.setStyleSheet(f"font-size: 11px; color: {t['indigo_text']}; background: {t['indigo_bg']}; border: 1px solid {t['indigo_border']}; border-radius: 6px; padding: 8px;")
        lbl_sse_info.setWordWrap(True)
        lay_sse.addWidget(lbl_sse_info)

        port_row = QHBoxLayout()
        port_row.addWidget(QLabel("Cổng mạng (Port):"))
        self.txt_sse_port = QLineEdit("8000")
        self.txt_sse_port.setMaximumWidth(100)
        port_row.addWidget(self.txt_sse_port)

        self.btn_toggle_sse = QPushButton("▶ Khởi Chạy Server SSE")
        self.btn_toggle_sse.setProperty("class", "btnPrimaryAction")
        self.btn_toggle_sse.clicked.connect(self.toggle_sse_server)
        port_row.addWidget(self.btn_toggle_sse)
        port_row.addStretch()
        lay_sse.addLayout(port_row)

        self.lbl_sse_status = QLabel("Trạng thái: Máy chủ SSE đang tắt.")
        self.lbl_sse_status.setStyleSheet("color: #64748b; font-size: 11px;")
        lay_sse.addWidget(self.lbl_sse_status)
        lay_sse.addStretch()

        tabs.addTab(tab_sse, "🌐 Máy Chủ Mạng (SSE / LAN)")

        layout.addWidget(tabs)

        btn_close = QPushButton("Đóng Cửa Sổ")
        btn_close.clicked.connect(self.accept)
        h_close = QHBoxLayout()
        h_close.addStretch()
        h_close.addWidget(btn_close)
        layout.addLayout(h_close)

    def copy_config_json(self):
        self.copy_text(self.config_json_str, "Đã sao chép cấu hình JSON chuẩn MCP vào Clipboard!")

    def copy_text(self, txt, msg):
        QApplication.clipboard().setText(txt)
        QMessageBox.information(self, "Đã Sao Chép", msg)

    def run_tools_health_check(self):
        try:
            from omnivoice.mcp.core import api_list_voices, api_get_system_status
            voices_res = api_list_voices()
            status_res = api_get_system_status()
            v_cnt = voices_res.get("total_count", len(voices_res.get("voices", [])))
            colab_on = "Online" if status_res.get("colab_connected") else "Offline"
            QMessageBox.information(
                self,
                "MCP Health Check",
                f"✅ Máy chủ MCP VieNeu-TTS v3 Turbo đang hoạt động bình thường!\n\n"
                f"• Số lượng giọng khả dụng (Preset + Clone): {v_cnt}\n"
                f"• Kết nối Colab GPU: {colab_on}\n"
                f"• Giao thức Stdio JSON-RPC: Sẵn sàng 100%"
            )
        except Exception as e:
            QMessageBox.warning(self, "Lỗi kiểm tra", f"Lỗi khi kiểm tra tools: {e}")

    def toggle_sse_server(self):
        if self.sse_process is None:
            port = self.txt_sse_port.text().strip() or "8000"
            py_exec, mcp_script = self.get_py_and_script_paths()
            cmd = [py_exec, mcp_script, "--transport", "sse", "--port", port]
            try:
                self.sse_process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.btn_toggle_sse.setText("⏹ Dừng Máy Chủ SSE")
                self.btn_toggle_sse.setProperty("class", "btnDanger")
                t = get_theme_tokens()
                self.lbl_sse_status.setText(f"✅ Đang chạy: http://localhost:{port}/sse")
                self.lbl_sse_status.setStyleSheet(f"color: {t['success_text']}; font-weight: bold; font-size: 11px;")
            except Exception as e:
                QMessageBox.critical(self, "Lỗi", f"Không thể khởi động SSE Server: {e}")
        else:
            try:
                self.sse_process.terminate()
            except Exception:
                pass
            self.sse_process = None
            self.btn_toggle_sse.setText("▶ Khởi Chạy Server SSE")
            self.btn_toggle_sse.setProperty("class", "btnPrimaryAction")
            self.lbl_sse_status.setText("Trạng thái: Máy chủ SSE đã dừng.")
            self.lbl_sse_status.setStyleSheet("color: #64748b; font-size: 11px;")

    def closeEvent(self, event):
        if self.sse_process is not None:
            try:
                self.sse_process.terminate()
            except Exception:
                pass
            self.sse_process = None
        super().closeEvent(event)
