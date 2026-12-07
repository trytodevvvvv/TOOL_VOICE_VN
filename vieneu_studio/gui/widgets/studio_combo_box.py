"""
Modern Studio & DAW UI Widgets
"""
from PySide6.QtWidgets import QComboBox
from PySide6.QtCore import Qt
from vieneu_studio.gui import styles


class StudioComboBox(QComboBox):
    def __init__(self, items=None, parent=None, editable=False):
        super().__init__(parent)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setEditable(editable)
        if editable and self.lineEdit():
            self.setCompleter(None)

        self.refresh_theme_style()
        if self.view():
            self.view().setTextElideMode(Qt.ElideRight)
        if items:
            self.addItems(items)

    def refresh_theme_style(self):
        chev = "chevron_down_light.png" if styles.CURRENT_THEME == "light" else "chevron_down.png"
        self.setStyleSheet(f"""
            QComboBox {{
                border-radius: 6px;
                padding: 2px 22px 2px 9px;
                margin: 3px 4px;
                font-size: 11.5px;
                font-weight: 600;
                min-height: 24px;
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: center right;
                width: 20px;
                border: none;
                background: transparent;
            }}
            QComboBox::down-arrow {{
                image: url("user_data/vieneu/assets/{chev}");
                width: 12px;
                height: 12px;
                margin-right: 4px;
            }}
        """)

    def wheelEvent(self, event):
        from vieneu_studio.gui.styles import scroll_parent_scroll_area
        scroll_parent_scroll_area(self, event)
        event.accept()
