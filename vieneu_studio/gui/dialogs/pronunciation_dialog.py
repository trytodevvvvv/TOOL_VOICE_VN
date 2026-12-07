"""
Pronunciation Lexicon & Non-Verbal Reference Dialog for VieNeu-TTS v3 Turbo Studio.
Allows users to manage word substitutions and view VieNeu native emotion cues & pauses.
"""
from PySide6.QtGui import QFont, QColor
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QLineEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget, QWidget,
    QMessageBox, QFrame, QTextEdit, QScrollArea
)

from vieneu_studio.utils.non_verbal import (
    NATIVE_NON_VERBAL_TAGS, DEFAULT_PRONUNCIATION_LEXICON,
    load_pronunciation_lexicon, save_pronunciation_lexicon, scan_unmapped_foreign_words
)
from vieneu_studio.gui.styles import get_theme_tokens


class PronunciationLexiconDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📖 Thư Viện Điều Khiển Phi Ngôn Ngữ & Phát Âm (VieNeu Non-Verbal & Lexicon)")
        self.resize(850, 620)
        self.setMinimumSize(750, 520)

        self.lexicon = load_pronunciation_lexicon()
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        t = get_theme_tokens()

        lbl_title = QLabel("📖 ĐIỀU KHIỂN PHÁT ÂM & THẺ BIỂU CẢM (VIENEU NON-VERBAL STUDIO)")
        lbl_title.setStyleSheet(f"font-size: 15px; font-weight: 800; color: {t['accent_text']}; letter-spacing: 0.5px;")
        layout.addWidget(lbl_title)

        lbl_sub = QLabel(
            "Tùy chỉnh từ điển viết tắt (từ gốc giữ nguyên để VieNeu đọc chuẩn song ngữ Anh-Việt) và tra cứu 3 thẻ biểu cảm gốc ([cười], [thở dài], [hắng giọng])."
        )
        lbl_sub.setStyleSheet(f"color: {t['text_muted']}; font-size: 12px; margin-bottom: 4px;")
        lbl_sub.setWordWrap(True)
        layout.addWidget(lbl_sub)

        tabs = QTabWidget()
        tabs.addTab(self._create_lexicon_tab(), "📚 Từ Điển Phát Âm")
        tabs.addTab(self._create_tags_reference_tab(), "🎭 3 Thẻ Biểu Cảm Gốc VieNeu")
        tabs.addTab(self._create_syntax_guide_tab(), "💡 Cú Pháp Inline & Ngắt Nghỉ")
        layout.addWidget(tabs, stretch=1)

        btn_bar = QHBoxLayout()
        btn_bar.addStretch()

        self.btn_save = QPushButton("💾 Lưu Thay Đổi")
        self.btn_save.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #059669);
                color: #ffffff;
                font-weight: bold;
                padding: 8px 24px;
                border-radius: 6px;
            }
            QPushButton:hover {
                background: #10b981;
            }
        """)
        self.btn_save.clicked.connect(self.save_and_close)

        btn_close = QPushButton("Đóng")
        btn_close.setProperty("class", "btnSecondary")
        btn_close.setStyleSheet("padding: 8px 20px;")
        btn_close.clicked.connect(self.accept)

        btn_bar.addWidget(self.btn_save)
        btn_bar.addWidget(btn_close)
        layout.addLayout(btn_bar)

    def _create_lexicon_tab(self) -> QWidget:
        t = get_theme_tokens()
        widget = QWidget()
        vbox = QVBoxLayout(widget)
        vbox.setContentsMargins(8, 12, 8, 8)
        vbox.setSpacing(10)

        tool_bar = QHBoxLayout()
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("🔍 Tìm kiếm nhanh từ gốc hoặc phiên âm...")
        self.txt_search.setStyleSheet(
            f"background: {t['surface_code']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 6px 10px; color: {t['text_primary']};"
        )
        self.txt_search.textChanged.connect(self.populate_table)

        btn_load_football = QPushButton("⚽ Nạp Từ Điển Viết Tắt Bóng Đá")
        btn_load_football.setStyleSheet("""
            QPushButton {
                background: #0284c7;
                color: #ffffff;
                font-weight: bold;
                padding: 6px 12px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover {
                background: #0369a1;
            }
        """)
        btn_load_football.clicked.connect(self.load_default_football_lexicon)

        btn_scan_script = QPushButton("🔍 Quét Kịch Bản Đang Mở")
        btn_scan_script.setStyleSheet("""
            QPushButton {
                background: #0d9488;
                color: #ffffff;
                font-weight: bold;
                padding: 6px 12px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover {
                background: #0f766e;
            }
        """)
        btn_scan_script.clicked.connect(self.scan_active_workflow_script)

        tool_bar.addWidget(self.txt_search, stretch=1)
        tool_bar.addWidget(btn_load_football)
        tool_bar.addWidget(btn_scan_script)
        vbox.addLayout(tool_bar)

        action_bar = QHBoxLayout()

        self.txt_orig = QLineEdit()
        self.txt_orig.setPlaceholderText("Từ gốc viết tắt/từ cần gắn thẻ (vd: VFF, FIFA, PSG...)")
        self.txt_orig.setStyleSheet(f"background: {t['surface_code']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 6px 10px; color: {t['text_primary']};")

        self.txt_reading = QLineEdit()
        self.txt_reading.setPlaceholderText("Cách đọc thay thế hoặc thẻ <en>...</en> (vd: Liên đoàn Bóng đá Việt Nam, <en>FIFA</en>...)")
        self.txt_reading.setStyleSheet(f"background: {t['surface_code']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 6px 10px; color: {t['text_primary']};")

        btn_add = QPushButton("➕ Thêm Từ")
        btn_add.setProperty("class", "btnPrimaryAction")
        btn_add.setStyleSheet("font-weight: bold; padding: 6px 16px;")
        btn_add.clicked.connect(self.add_lexicon_entry)

        action_bar.addWidget(self.txt_orig, stretch=2)
        action_bar.addWidget(self.txt_reading, stretch=2)
        action_bar.addWidget(btn_add)
        vbox.addLayout(action_bar)

        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Từ Viết Tắt / Ký Hiệu Gốc", "Cách Đọc Thay Thế Cho AI", "Thao Tác"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.table.setColumnWidth(2, 90)
        self.table.setStyleSheet(f"""
            QTableWidget {{
                background: {t['table_bg']};
                border: 1px solid {t['border']};
                gridline-color: {t['table_grid']};
                border-radius: 6px;
                color: {t['text_primary']};
            }}
            QHeaderView::section {{
                background: {t['table_header_bg']};
                color: {t['table_header_fg']};
                font-weight: bold;
                padding: 6px;
                border: none;
                border-bottom: 1px solid {t['border']};
            }}
        """)
        vbox.addWidget(self.table, stretch=1)

        self.populate_table()
        return widget

    def _sync_table_edits_to_dict(self):
        if not hasattr(self, "table"):
            return
        for row in range(self.table.rowCount()):
            item_0 = self.table.item(row, 0)
            item_1 = self.table.item(row, 1)
            if item_0 and item_1:
                k = item_0.text().strip()
                v = item_1.text().strip()
                if k and v:
                    self.lexicon[k] = v

    def populate_table(self):
        t = get_theme_tokens()
        query = self.txt_search.text().strip().lower() if hasattr(self, "txt_search") else ""
        self.table.setRowCount(0)
        for orig, reading in sorted(self.lexicon.items()):
            if query and query not in orig.lower() and query not in reading.lower():
                continue
            row = self.table.rowCount()
            self.table.insertRow(row)

            item_orig = QTableWidgetItem(orig)
            item_orig.setFont(QFont("Segoe UI", 10, QFont.Bold))
            item_orig.setForeground(QColor(t["accent_text"]))

            item_reading = QTableWidgetItem(reading)
            item_reading.setFont(QFont("Segoe UI", 10))
            item_reading.setForeground(QColor(t["success_text"]))

            btn_del = QPushButton("🗑️ Xóa")
            btn_del.setStyleSheet("""
                QPushButton {
                    background: #dc2626;
                    color: white;
                    border: none;
                    border-radius: 3px;
                    padding: 4px;
                }
                QPushButton:hover {
                    background: #b91c1c;
                }
            """)
            btn_del.clicked.connect(lambda _, w=orig: self.delete_lexicon_entry(w))

            self.table.setItem(row, 0, item_orig)
            self.table.setItem(row, 1, item_reading)
            self.table.setCellWidget(row, 2, btn_del)

    def load_default_football_lexicon(self):
        self._sync_table_edits_to_dict()
        added = 0
        for k, v in DEFAULT_PRONUNCIATION_LEXICON.items():
            if k not in self.lexicon:
                self.lexicon[k] = v
                added += 1
        self.populate_table()
        QMessageBox.information(
            self,
            "Đã nạp Từ Điển Bóng Đá",
            f"Đã bổ sung {added} từ mới (Tổng cộng: {len(self.lexicon)} mục trong từ điển)!"
        )

    def scan_active_workflow_script(self):
        self._sync_table_edits_to_dict()
        script_text = ""
        parent = self.parent()
        if parent and hasattr(parent, "current_wf"):
            wf = parent.current_wf()
            if wf is not None:
                if hasattr(wf, "txt_synth_text"):
                    script_text = wf.txt_synth_text.toPlainText().strip()
                elif hasattr(wf, "clone_tab") and hasattr(wf.clone_tab, "text_input"):
                    script_text = wf.clone_tab.text_input.toPlainText().strip()
        if not script_text:
            QMessageBox.information(
                self,
                "Thông báo",
                "Không tìm thấy văn bản trong ô Kịch Bản (Voice Clone) của Workflow hiện tại để quét."
            )
            return

        unmapped = scan_unmapped_foreign_words(script_text, self.lexicon)
        if not unmapped:
            QMessageBox.information(
                self,
                "Hoàn tất kiểm tra",
                "✅ Không phát hiện thêm từ nước ngoài/viết tắt nào chưa có trong từ điển!"
            )
        else:
            preview = ", ".join(unmapped[:25])
            if len(unmapped) > 25:
                preview += f" (+{len(unmapped) - 25} từ khác)"
            self.txt_orig.setText(unmapped[0])
            self.txt_reading.setFocus()
            QMessageBox.information(
                self,
                "Phát hiện từ nước ngoài / viết tắt",
                f"Tìm thấy {len(unmapped)} từ nước ngoài chưa có trong từ điển (Lưu ý: VieNeu đọc chuẩn sẵn tiếng Anh nên chỉ cần thêm từ nếu phát âm chưa ưng ý):\n\n{preview}\n\n"
                f"Đã điền sẵn từ '{unmapped[0]}' vào ô thêm nhanh."
            )

    def add_lexicon_entry(self):
        self._sync_table_edits_to_dict()
        orig = self.txt_orig.text().strip()
        reading = self.txt_reading.text().strip()
        if not orig:
            QMessageBox.warning(self, "Lỗi", "Vui lòng nhập từ gốc cần thay thế!")
            return
        if not reading:
            QMessageBox.warning(self, "Lỗi", "Vui lòng nhập cách đọc thay thế cho AI!")
            return

        self.lexicon[orig] = reading
        self.txt_orig.clear()
        self.txt_reading.clear()
        self.populate_table()

    def delete_lexicon_entry(self, word: str):
        self._sync_table_edits_to_dict()
        if word in self.lexicon:
            del self.lexicon[word]
            self.populate_table()

    def save_and_close(self):
        self._sync_table_edits_to_dict()
        save_pronunciation_lexicon(self.lexicon)
        QMessageBox.information(self, "Thành công", f"Đã lưu thành công {len(self.lexicon)} mục trong từ điển phát âm!")
        self.accept()

    def _create_tags_reference_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(8)

        t = get_theme_tokens()
        intro = QLabel(
            "<b>3 Thẻ Biểu Cảm Gốc Của VieNeu-TTS v3 Turbo:</b> Chỉ cần chèn đúng 3 thẻ này vào lời thoại, mô hình tự động thể hiện tiếng cười, thở dài hoặc hắng giọng tự nhiên. (Các thẻ cũ không còn tương thích sẽ được hệ thống dọn sạch hoặc quy đổi tự động)."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {t['text_secondary']}; font-size: 12px; margin-bottom: 6px;")
        vbox.addWidget(intro)

        for tag_str, meta in NATIVE_NON_VERBAL_TAGS.items():
            card = QFrame()
            card.setStyleSheet(f"""
                QFrame {{
                    background: {t['surface_alt']};
                    border: 1px solid {t['border']};
                    border-radius: 6px;
                    padding: 8px 12px;
                }}
            """)
            c_layout = QHBoxLayout(card)
            c_layout.setContentsMargins(6, 6, 6, 6)

            lbl_tag = QLabel(f"{meta['icon']} <b style='color: {t['purple_text']}; font-size: 13px;'>{tag_str}</b>")
            lbl_tag.setMinimumWidth(160)

            info_txt = (
                f"<b style='color: {t['accent_text']};'>{meta['name']}</b> ({meta['category_name']})<br>"
                f"<span style='color: {t['text_muted']};'>Tác dụng:</span> {meta['desc']}<br>"
                f"<span style='color: {t['text_muted']};'>Ví dụ:</span> <i>\"{meta['example']}\"</i>"
            )
            lbl_desc = QLabel(info_txt)
            lbl_desc.setWordWrap(True)

            c_layout.addWidget(lbl_tag)
            c_layout.addWidget(lbl_desc, stretch=1)
            vbox.addWidget(card)

        vbox.addStretch()
        scroll.setWidget(container)
        return scroll

    def _create_syntax_guide_tab(self) -> QWidget:
        t = get_theme_tokens()
        widget = QWidget()
        vbox = QVBoxLayout(widget)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(12)

        info = QTextEdit()
        info.setReadOnly(True)
        info.setStyleSheet(f"background: {t['surface_code']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 12px; color: {t['text_primary']};")

        html = f"""
        <h3 style='color: {t['accent_text']}; margin-top: 0;'>1. Cú Pháp Thay Thế Phiên Âm Nhanh (Inline Phonetic)</h3>
        <p>Để ép cách đọc cho riêng một từ ngay trong câu (mà không cần lưu vào từ điển toàn cục):</p>
        <p style='background: {t['surface_alt']}; padding: 8px; border-radius: 4px; font-family: monospace;'>
            Cú pháp: <b>{{từ_gốc|cách_đọc}}</b>
        </p>
        <ul>
            <li>Ví dụ 1: <code>Sân vận động {{Signal Iduna Park|Xích-nan I-đu-na Pác}} tối nay chật kín khán giả.</code></li>
            <li>Ví dụ 2: <code>Liên đoàn {{VFF|Vi-Ép-Ép}} vừa công bố danh sách triệu tập.</code></li>
            <li>Lưu ý: Với các CLB & cầu thủ tiếng Anh thông dụng như Arsenal, Tottenham, Premier League, Derby, VAR... bạn cứ để nguyên tiếng Anh để VieNeu-TTS v3 Turbo tự đọc chuẩn bản ngữ!</li>
        </ul>

        <h3 style='color: {t['purple_text']};'>2. Điều Khiển Ngắt Nghỉ Chuẩn Xác Từng Mili-giây (Temporal Pause)</h3>
        <p>Chèn khoảng lặng chuẩn xác để tạo điểm nhấn hoặc chuyển mục bản tin:</p>
        <p style='background: {t['surface_alt']}; padding: 8px; border-radius: 4px; font-family: monospace;'>
            Cú pháp: <b>[pause:0.5s]</b> hoặc <b>[pause:1.0s]</b> hoặc <b>[pause]</b>
        </p>
        <ul>
            <li><code>[pause:0.3s]</code>: Nghỉ siêu ngắn (300ms) - chuyển ý nhẹ.</li>
            <li><code>[pause:0.5s]</code>: Nghỉ vừa chuẩn (500ms) - ngắt nhịp cuối cụm tin.</li>
            <li><code>[pause:0.8s]</code>: Nghỉ lắng đọng (800ms) - nhấn mạnh nhận định.</li>
            <li><code>[pause:1.5s]</code>: Nghỉ dài (1.5s) - chuyển sang tin mới.</li>
        </ul>

        <h3 style='color: {t['success_text']};'>3. Alias Biểu Cảm Tự Động Chuẩn Hóa Sang VieNeu</h3>
        <p>Hệ thống tự động quy đổi các thẻ ngắn gọn phổ biến về 3 thẻ gốc của VieNeu:</p>
        <ul>
            <li><code>[laugh]</code> / <code>[laughter]</code> / <code>[cuoi]</code> ➔ tự động thành <code>[cười]</code></li>
            <li><code>[sigh]</code> / <code>[tho-dai]</code> ➔ tự động thành <code>[thở dài]</code></li>
            <li><code>[clear-throat]</code> / <code>[hang-giong]</code> ➔ tự động thành <code>[hắng giọng]</code></li>
        </ul>
        """
        info.setHtml(html)
        vbox.addWidget(info)
        return widget
