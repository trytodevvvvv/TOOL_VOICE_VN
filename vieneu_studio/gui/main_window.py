"""
MainWindow with Multi-Workflow Sidebar & Top Action Bar (VieNeu-TTS v3 Turbo Edition)
"""
import os
import json
import logging

from PySide6.QtCore import Qt, QTimer, QObject, QEvent
from PySide6.QtGui import QKeySequence, QShortcut, QPainter
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QListWidget, QListWidgetItem,
    QStackedWidget, QMessageBox, QFrame, QInputDialog,
    QSplitter, QDialog, QComboBox, QSlider, QAbstractSpinBox, QSizePolicy
)

from vieneu_studio.utils.non_verbal import migrate_legacy_user_data
from vieneu_studio.gui.styles import (
    ensure_ui_assets, paint_aurora_backdrop,
    apply_elevated_shadow, scroll_parent_scroll_area,
    install_liquid_messagebox, get_theme_stylesheet, get_theme_tokens
)
from vieneu_studio.gui.dialogs import (
    AboutDialog, SettingsDialog, McpServerDialog, CreateVoiceDialog, PronunciationLexiconDialog
)
from vieneu_studio.gui.voice_library import VoiceLibraryDialog
from vieneu_studio.gui.workflow_widget import WorkflowWidget
from vieneu_studio.utils.voice_utils import is_preset_voice, format_preset_display_name


class WheelGuardFilter(QObject):
    """Khóa lăn chuột nhảy giá trị ngoài ý muốn trên QComboBox/QSlider/QSpinBox."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and isinstance(obj, (QComboBox, QSlider, QAbstractSpinBox)):
            scroll_parent_scroll_area(obj, event)
            event.accept()
            return True
        return super().eventFilter(obj, event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        migrate_legacy_user_data()
        ensure_ui_assets(force=True)
        install_liquid_messagebox()
        app = QApplication.instance()
        if app is not None and not hasattr(app, "_vieneu_wheel_guard"):
            app._vieneu_wheel_guard = WheelGuardFilter(app)
            app.installEventFilter(app._vieneu_wheel_guard)
        self.workflows = []
        self.next_workflow_id = 1
        self._standby_workflow = None
        self.default_output_dir = os.path.abspath(os.path.join("user_data", "vieneu", "outputs"))
        self.app_config = self.load_app_config()
        if app is not None:
            app.setStyleSheet(get_theme_stylesheet(self.app_config.get("ui_theme", "dark")))

        self._save_wf_timer = QTimer(self)
        self._save_wf_timer.setSingleShot(True)
        self._save_wf_timer.setInterval(45)
        self._save_wf_timer.timeout.connect(self.save_workflows_config)

        self.init_ui()
        self.load_workflows_config()
        QTimer.singleShot(220, self._prepare_standby_workflow)
        QTimer.singleShot(600, self._prewarm_runtime_background)

    def _apply_app_defaults_to_workflow(self, wf: WorkflowWidget):
        """Áp dụng thông số mặc định từ app_config lên Workflow mới tạo."""
        wf._is_initializing = True
        try:
            temp_i = int(round(float(self.app_config.get("temperature", 0.80)) * 100))
            top_p_i = int(round(float(self.app_config.get("top_p", 0.95)) * 100))
            top_k_i = int(self.app_config.get("top_k", 25))
            rep_i = int(round(float(self.app_config.get("repetition_penalty", 1.20)) * 100))
            if hasattr(wf, "slider_temp"):
                wf.slider_temp.setValue(max(10, min(150, temp_i)))
                wf.lbl_temp.setText(f"{wf.slider_temp.value() / 100:.2f}")
            if hasattr(wf, "slider_top_p"):
                wf.slider_top_p.setValue(max(10, min(100, top_p_i)))
                wf.lbl_top_p.setText(f"{wf.slider_top_p.value() / 100:.2f}")
            if hasattr(wf, "slider_top_k"):
                wf.slider_top_k.setValue(max(1, min(100, top_k_i)))
                wf.lbl_top_k.setText(str(wf.slider_top_k.value()))
            if hasattr(wf, "slider_rep_penalty"):
                wf.slider_rep_penalty.setValue(max(100, min(200, rep_i)))
                wf.lbl_rep_penalty.setText(f"{wf.slider_rep_penalty.value() / 100:.2f}")
            if hasattr(wf, "_sync_prosody_preset_combo"):
                wf._sync_prosody_preset_combo()
        finally:
            wf._is_initializing = False

    def _prepare_standby_workflow(self):
        if self._standby_workflow is not None:
            return
        try:
            wf = WorkflowWidget(0, "Standby", None)
            self._apply_app_defaults_to_workflow(wf)
            self.stack_workflows.addWidget(wf)
            if self.stack_workflows.width() > 50 and self.stack_workflows.height() > 50:
                wf.resize(self.stack_workflows.size())
                if wf.layout() is not None:
                    wf.layout().activate()
                wf.grab()
            self._standby_workflow = wf
        except Exception:
            self._standby_workflow = None

    def schedule_save_workflows_config(self):
        self._save_wf_timer.start()

    def paintEvent(self, event):
        painter = QPainter(self)
        paint_aurora_backdrop(self, painter)
        painter.end()

    def _prewarm_runtime_background(self):
        import threading

        def _worker():
            try:
                import torch  # noqa: F401
                from vieneu_studio.models.config import VieNeuGenerationConfig  # noqa: F401
            except Exception:
                pass

        t = threading.Thread(target=_worker, daemon=True, name="VieNeu-Prewarm")
        t.start()

    def load_app_config(self):
        cfg_path = os.path.join("user_data", "vieneu", "config.json")
        default_cfg = {
            "hf_token": "",
            "temperature": 0.80,
            "top_p": 0.95,
            "top_k": 25,
            "repetition_penalty": 1.20,
            "default_steps": 64,
            "cross_lingual_steps": 64,
            "ui_theme": "dark",
        }
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        default_cfg.update(data)
            except Exception as e:
                logging.warning(f"Failed to load config.json: {e}")
        return default_cfg

    def save_app_config(self, cfg=None):
        if cfg is not None:
            self.app_config = cfg
        cfg_path = os.path.join("user_data", "vieneu", "config.json")
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        try:
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(self.app_config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logging.warning(f"Failed to save config.json: {e}")

    def init_ui(self):
        self.setWindowTitle("Đặng Bảo Hưng - 0338484668 - VieNeu-TTS v3 Turbo Studio (Colab / Kaggle GPU)")
        self.resize(1600, 920)
        self.setMinimumSize(1260, 760)

        try:
            screen = QApplication.primaryScreen()
            if screen:
                screen_geo = screen.availableGeometry()
                x = max(0, (screen_geo.width() - 1600) // 2)
                y = max(0, (screen_geo.height() - 920) // 2)
                self.move(x, y)
        except Exception:
            pass

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        header_frame = QFrame()
        header_frame.setObjectName("heroHeaderFrame")
        top_bar = QHBoxLayout(header_frame)
        top_bar.setContentsMargins(14, 8, 14, 8)
        top_bar.setSpacing(7)

        lbl_app_title = QLabel(
            "🎙️ <span style='color: #3b82f6; font-weight: 800;'>VIENEU-TTS V3 TURBO</span> "
            "<span style='font-weight: 700;'>VN STUDIO</span>"
        )
        lbl_app_title.setStyleSheet("font-size: 15px; letter-spacing: 0.4px; background: transparent;")
        lbl_app_title.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        top_bar.addWidget(lbl_app_title)

        self.lbl_edition_badge = QLabel("48kHz VI + EN")
        self.lbl_edition_badge.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.lbl_edition_badge.setToolTip("VieNeu-TTS v3 Turbo Enhanced 48kHz · Song ngữ Anh–Việt")
        top_bar.addWidget(self.lbl_edition_badge)
        self._apply_main_theme_tokens()

        top_bar.addStretch(1)

        btn_voice_lib_top = QPushButton("🎧 Thư Viện Giọng")
        btn_voice_lib_top.setProperty("class", "btnPrimaryAction")
        btn_voice_lib_top.setToolTip("Duyệt 23+ giọng Preset VieNeu & kho giọng Clone cá nhân, nghe thử và quản lý (Ctrl+L)")
        btn_voice_lib_top.clicked.connect(self.open_voice_library_dialog)

        btn_create_voice_top = QPushButton("🧬 Tạo Giọng Mới")
        btn_create_voice_top.setProperty("class", "btnSecondary")
        btn_create_voice_top.setToolTip("Tạo & chuẩn hóa profile giọng nói 48kHz từ file mẫu .wav/.mp3")
        btn_create_voice_top.clicked.connect(self.open_create_voice_dialog)

        btn_lexicon_top = QPushButton("📖 Phiên Âm")
        btn_lexicon_top.setProperty("class", "btnSecondary")
        btn_lexicon_top.setToolTip("Quản lý Từ điển phát âm toàn cục và 3 Thẻ biểu cảm gốc VieNeu (Ctrl+P)")
        btn_lexicon_top.clicked.connect(self.open_lexicon_dialog)

        self.btn_theme_toggle = QPushButton()
        self.btn_theme_toggle.setProperty("class", "btnSecondary")
        self.btn_theme_toggle.setToolTip("Chuyển đổi nhanh giữa Giao diện Tối dịu mắt và Giao diện Sáng ban ngày")
        self.btn_theme_toggle.clicked.connect(self.toggle_ui_theme)
        self._update_theme_button_label()

        btn_about = QPushButton("📘 Hướng Dẫn")
        btn_about.setProperty("class", "btnSecondary")
        btn_about.setToolTip("Giới thiệu VieNeu Studio & Hướng dẫn lấy Hugging Face Token")
        btn_about.clicked.connect(self.show_about)

        btn_mcp = QPushButton("🔌 MCP")
        btn_mcp.setProperty("class", "btnSecondary")
        btn_mcp.setToolTip("Quản lý kết nối Giao thức MCP cho Claude Desktop, Cursor, Antigravity...")
        btn_mcp.clicked.connect(self.show_mcp_dialog)

        btn_settings = QPushButton("⚙️ Cài Đặt")
        btn_settings.setProperty("class", "btnSecondary")
        btn_settings.setToolTip("Thiết lập thông số mặc định VieNeu-TTS v3 Turbo")
        btn_settings.clicked.connect(self.show_settings)

        for top_btn in (
            btn_voice_lib_top,
            btn_create_voice_top,
            btn_lexicon_top,
            self.btn_theme_toggle,
            btn_about,
            btn_mcp,
            btn_settings,
        ):
            top_btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            top_btn.setMinimumHeight(31)
            top_bar.addWidget(top_btn)

        apply_elevated_shadow(header_frame, blur_radius=32, offset_y=6, alpha=170)
        main_layout.addWidget(header_frame)

        QShortcut(QKeySequence("Ctrl+L"), self, activated=self.open_voice_library_dialog)
        QShortcut(QKeySequence("Ctrl+P"), self, activated=self.open_lexicon_dialog)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)

        sidebar_widget = QFrame()
        sidebar_widget.setObjectName("sidebarCard")
        apply_elevated_shadow(sidebar_widget, blur_radius=36, offset_y=8, alpha=180)
        sidebar_widget.setMinimumWidth(215)
        sidebar_widget.setMaximumWidth(360)
        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.setContentsMargins(10, 10, 10, 10)
        sidebar_layout.setSpacing(8)

        wf_btn_row = QHBoxLayout()
        wf_btn_row.setSpacing(6)
        self.btn_add_wf = QPushButton("➕ Thêm WF")
        self.btn_add_wf.setProperty("class", "btnNewWorkflow")
        self.btn_add_wf.setToolTip("Tạo thêm một Workflow mới với cấu hình mặc định")
        self.btn_add_wf.clicked.connect(self.add_new_workflow)

        self.btn_del_wf = QPushButton("🗑️ Xóa")
        self.btn_del_wf.setProperty("class", "btnDeleteWorkflow")
        self.btn_del_wf.setToolTip("Xóa Workflow đang chọn khỏi danh sách")
        self.btn_del_wf.clicked.connect(self.delete_current_workflow)

        wf_btn_row.addWidget(self.btn_add_wf, stretch=3)
        wf_btn_row.addWidget(self.btn_del_wf, stretch=2)
        sidebar_layout.addLayout(wf_btn_row)

        self.lbl_wf_title = QLabel("DANH SÁCH WORKFLOW")
        self._apply_sidebar_theme_tokens()
        sidebar_layout.addWidget(self.lbl_wf_title)

        self.list_workflows = QListWidget()
        self.list_workflows.setObjectName("workflowList")
        self.list_workflows.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list_workflows.setTextElideMode(Qt.ElideRight)

        self.list_workflows.currentRowChanged.connect(self.on_workflow_selected)
        self.list_workflows.itemDoubleClicked.connect(self.rename_current_workflow)

        shortcut_f2 = QShortcut(QKeySequence(Qt.Key_F2), self.list_workflows)
        shortcut_f2.activated.connect(self.rename_current_workflow)

        sidebar_layout.addWidget(self.list_workflows, stretch=1)

        self.btn_rename_wf = QPushButton("✏️ Đổi tên Workflow (F2)")
        self.btn_rename_wf.setProperty("class", "btnRenameWorkflow")
        self.btn_rename_wf.setToolTip("Đổi tên workflow đang chọn (F2 hoặc nhấp đúp chuột)")
        self.btn_rename_wf.clicked.connect(self.rename_current_workflow)
        sidebar_layout.addWidget(self.btn_rename_wf)

        splitter.addWidget(sidebar_widget)

        self.stack_workflows = QStackedWidget()
        splitter.addWidget(self.stack_workflows)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([240, 1060])

        main_layout.addWidget(splitter, stretch=1)

    def current_wf(self):
        cur_row = self.list_workflows.currentRow()
        if 0 <= cur_row < len(self.workflows):
            return self.workflows[cur_row]
        return None

    def add_new_workflow(self, name=None, data=None, save_config: bool = True):
        if isinstance(name, bool):
            name = None
        wf_id = self.next_workflow_id
        self.next_workflow_id += 1

        if not name:
            name = f"Workflow {len(self.workflows) + 1}"
        elif str(name).isdigit():
            name = f"Workflow {name}"

        if self._standby_workflow is not None and data is None:
            wf_widget = self._standby_workflow
            self._standby_workflow = None
            wf_widget.workflow_id = wf_id
            wf_widget.set_workflow_name(name)
            self._apply_app_defaults_to_workflow(wf_widget)
            wf_widget.status_updated.connect(self.on_workflow_status_updated)
        else:
            wf_widget = WorkflowWidget(wf_id, name, None)
            wf_widget.status_updated.connect(self.on_workflow_status_updated)
            if data:
                wf_widget._is_initializing = True
                wf_widget.from_dict(data)
                wf_widget._is_initializing = False
            else:
                self._apply_app_defaults_to_workflow(wf_widget)
            self.stack_workflows.addWidget(wf_widget)

        self.workflows.append(wf_widget)

        display_name = f"🎙️ {name}" if not name.startswith("🎙️") else name
        item = QListWidgetItem(display_name)
        item.setData(Qt.UserRole, wf_id)
        item.setToolTip(f"Workflow: {name}")
        self.list_workflows.addItem(item)

        self.list_workflows.setCurrentRow(len(self.workflows) - 1)

        if save_config:
            self.schedule_save_workflows_config()
            QTimer.singleShot(300, self._prepare_standby_workflow)
        return wf_widget

    def delete_current_workflow(self):
        curr_row = self.list_workflows.currentRow()
        if curr_row < 0:
            return

        if len(self.workflows) <= 1:
            QMessageBox.warning(self, "Thông báo", "Phải giữ lại ít nhất 1 Workflow để làm việc!")
            return

        target_wf = self.workflows[curr_row]
        reply = QMessageBox.question(
            self,
            "Xác nhận xóa",
            f"Bạn có chắc chắn muốn xóa '{target_wf.workflow_name}' không?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            if hasattr(target_wf, 'synth_worker') and target_wf.synth_worker.isRunning():
                target_wf.synth_worker.terminate()
            if hasattr(target_wf, 'srt_worker') and target_wf.srt_worker.isRunning():
                target_wf.srt_worker.terminate()
            if hasattr(target_wf, 'voice_worker') and target_wf.voice_worker.isRunning():
                target_wf.voice_worker.terminate()

            self.stack_workflows.removeWidget(target_wf)
            self.workflows.pop(curr_row)
            self.list_workflows.takeItem(curr_row)
            target_wf.deleteLater()

            new_row = min(curr_row, len(self.workflows) - 1)
            self.list_workflows.setCurrentRow(new_row)
            self.save_workflows_config()

    def rename_current_workflow(self):
        curr_row = self.list_workflows.currentRow()
        if curr_row < 0 or curr_row >= len(self.workflows):
            return

        wf = self.workflows[curr_row]
        new_name, ok = QInputDialog.getText(self, "Đổi tên Workflow", "Nhập tên mới cho Workflow:", QLineEdit.Normal, wf.workflow_name)
        if ok and new_name.strip():
            new_name = new_name.strip()
            wf.set_workflow_name(new_name)
            item = self.list_workflows.item(curr_row)
            item.setText(f"🎙️ {new_name}")
            item.setToolTip(f"Workflow: {new_name}")
            self.save_workflows_config()

    def on_workflow_selected(self, index):
        if 0 <= index < len(self.workflows):
            self.stack_workflows.setCurrentWidget(self.workflows[index])

    def on_workflow_status_updated(self, wf_id: int, status_code: str, detail: str):
        for idx, wf in enumerate(self.workflows):
            if wf.workflow_id == wf_id:
                item = self.list_workflows.item(idx)
                if item:
                    base_name = f"🎙️ {wf.workflow_name}"
                    if status_code == "running":
                        item.setText(f"{base_name}  ⏳ {detail}")
                    elif status_code == "done":
                        item.setText(f"{base_name}  ✅ Xong!")
                    elif status_code == "connected":
                        item.setText(f"{base_name}  🟢")
                    elif status_code == "error":
                        item.setText(f"{base_name}  ⚠️")
                    else:
                        item.setText(base_name)
                break

    def load_workflows_config(self):
        cfg_path = os.path.join("user_data", "vieneu", "workflows.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    wf_list = data.get("workflows", [])
                    if wf_list:
                        for item in wf_list:
                            self.add_new_workflow(name=item.get("name"), data=item, save_config=False)
                        if self.workflows:
                            self.list_workflows.setCurrentRow(0)
                            self.stack_workflows.setCurrentIndex(0)
                        return
            except Exception as e:
                logging.warning(f"Failed to load workflows config: {e}")

        self.add_new_workflow(name="Workflow 1", save_config=False)
        self.add_new_workflow(name="Workflow 2", save_config=False)
        self.add_new_workflow(name="Workflow 3", save_config=False)
        if self.workflows:
            self.list_workflows.setCurrentRow(0)
            self.stack_workflows.setCurrentIndex(0)
        self.save_workflows_config()

    def save_workflows_config(self):
        cfg_path = os.path.join("user_data", "vieneu", "workflows.json")
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        try:
            data = {"workflows": [wf.to_dict() for wf in self.workflows]}
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logging.warning(f"Failed to save workflows config: {e}")

    def _update_theme_button_label(self):
        cur = self.app_config.get("ui_theme", "dark")
        if hasattr(self, "btn_theme_toggle"):
            self.btn_theme_toggle.setText("☀️ Sáng" if cur == "light" else "🛡️ Tối")

    def _apply_main_theme_tokens(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_edition_badge"):
            self.lbl_edition_badge.setStyleSheet(f"""
                QLabel {{
                    background-color: {t['accent_bg']};
                    color: {t['accent_text']};
                    border: 1px solid {t['accent_border']};
                    border-radius: 6px;
                    padding: 2px 8px;
                    font-size: 10px;
                    font-weight: 700;
                    letter-spacing: 0.4px;
                }}
            """)

    def _apply_sidebar_theme_tokens(self):
        t = get_theme_tokens()
        if hasattr(self, "lbl_wf_title"):
            self.lbl_wf_title.setStyleSheet(
                f"font-weight: 700; font-size: 11px; color: {t['text_muted']}; letter-spacing: 0.8px; margin-top: 2px;"
            )

    def toggle_ui_theme(self):
        cur = self.app_config.get("ui_theme", "dark")
        new_theme = "light" if cur != "light" else "dark"
        self.app_config["ui_theme"] = new_theme
        self.save_app_config(self.app_config)
        self._update_theme_button_label()
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_theme_stylesheet(new_theme))
        self._apply_main_theme_tokens()
        self._apply_sidebar_theme_tokens()
        for wf in getattr(self, "workflows", []):
            if hasattr(wf, "refresh_theme_styles"):
                wf.refresh_theme_styles()
        self.update()

    def show_about(self):
        dialog = AboutDialog(self)
        dialog.exec()

    def show_settings(self):
        dialog = SettingsDialog(self.app_config, self)
        if dialog.exec() == QDialog.Accepted:
            self.app_config = dialog.get_config()
            self.save_app_config(self.app_config)
            tok = str(self.app_config.get("hf_token") or "").strip()
            tok_disp = (tok[:6] + "..." + tok[-4:]) if len(tok) > 12 else ("Đã lưu" if tok else "Chưa nhập")
            QMessageBox.information(
                self,
                "⚙️ Cài Đặt Hệ Thống",
                "Đã lưu thành công cấu hình VieNeu mặc định:\n\n"
                f"• Hugging Face Token: {tok_disp}\n"
                f"• Temperature: {self.app_config.get('temperature', 0.80):.2f}\n"
                f"• Top-P: {self.app_config.get('top_p', 0.95):.2f}\n"
                f"• Top-K: {self.app_config.get('top_k', 25)}\n"
                f"• Rep Penalty: {self.app_config.get('repetition_penalty', 1.20):.2f}\n\n"
                "Thông số mới sẽ tự áp dụng cho Workflow tạo mới. HF_TOKEN sẽ tự điền khi bạn bấm Copy Colab / Copy Kaggle."
            )

    def show_mcp_dialog(self):
        dialog = McpServerDialog(self)
        dialog.exec()

    def open_lexicon_dialog(self):
        dialog = PronunciationLexiconDialog(self)
        dialog.exec()

    def open_voice_library_dialog(self, target_combobox=None):
        cur_row = self.list_workflows.currentRow()
        active_client = None
        active_wf = None
        if 0 <= cur_row < len(self.workflows):
            active_wf = self.workflows[cur_row]
            if active_wf.colab_client.is_configured():
                active_client = active_wf.colab_client

        if not active_client:
            for wf in self.workflows:
                if wf.colab_client.is_configured():
                    active_client = wf.colab_client
                    break

        is_picker = (target_combobox is not None)
        dlg = VoiceLibraryDialog(colab_client=active_client, parent=self, picker_mode=is_picker)

        def apply_voice_to_ui(selected_name):
            display_choice = format_preset_display_name(selected_name) if is_preset_voice(selected_name) else selected_name
            if target_combobox:
                idx = target_combobox.findText(display_choice)
                if idx >= 0:
                    target_combobox.setCurrentIndex(idx)
                else:
                    target_combobox.addItem(display_choice)
                    target_combobox.setCurrentText(display_choice)
            elif active_wf:
                active_wf.apply_voice_from_library(display_choice)
            self.refresh_all_workflows_voices(newly_created_voice=display_choice)

        dlg.voice_applied.connect(apply_voice_to_ui)
        dlg.exec()

    def open_create_voice_dialog(self):
        cur_row = self.list_workflows.currentRow()
        default_url = ""
        active_client = None
        if 0 <= cur_row < len(self.workflows):
            active_wf = self.workflows[cur_row]
            default_url = active_wf.txt_colab_url.text().strip()
            if active_wf.colab_client.is_configured():
                active_client = active_wf.colab_client

        if not active_client:
            for wf in self.workflows:
                if wf.colab_client.is_configured():
                    active_client = wf.colab_client
                    default_url = wf.txt_colab_url.text().strip()
                    break

        dlg = CreateVoiceDialog(parent=self, default_url=default_url, existing_client=active_client)
        dlg.center_on_screen()
        dlg.exec()

    def refresh_all_workflows_voices(self, newly_created_voice=""):
        for wf in self.workflows:
            wf.refresh_created_voices(newly_created_voice=newly_created_voice)

    def closeEvent(self, event):
        self.save_workflows_config()
        super().closeEvent(event)
