"""Game profile management tab."""

import os
import logging

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLineEdit, QPushButton, QListWidget, QGroupBox, QMessageBox,
    QFileDialog, QDoubleSpinBox, QComboBox, QLabel, QTextEdit,
    QProgressBar, QScrollArea,
)
from PySide6.QtCore import Signal, QThread, Signal as QSignal

from gameml.types import GameProfile
from gameml.utils.config import Config
from gameml.utils.window import WindowManager

logger = logging.getLogger(__name__)


class KnowledgeBuildWorker(QThread):
    """Background thread for building the knowledge base + pseudo-labeling."""
    progress = QSignal(str, str, float)  # stage, detail, progress 0-1
    finished = QSignal(int)              # total chunks
    error = QSignal(str)

    def __init__(self, profile_name, wiki_urls, youtube_urls, yolo_model_path=""):
        super().__init__()
        self.profile_name = profile_name
        self.wiki_urls = wiki_urls
        self.youtube_urls = youtube_urls
        self.yolo_model_path = yolo_model_path

    def run(self):
        try:
            has_wiki = bool(self.wiki_urls)
            has_yt = bool(self.youtube_urls)

            # Progress allocation:
            #   wiki RAG:           0%  - 40%
            #   YouTube frames:     40% - 60%
            #   YOLO pseudo-label:  60% - 100%
            wiki_end = 0.4 if has_wiki else 0.0
            yt_end = wiki_end + (0.2 if has_yt else 0.0)

            # Phase 1: RAG knowledge base from wiki only
            from gameml.knowledge.rag import RAGEngine
            rag = RAGEngine(self.profile_name)

            def rag_progress(stage, detail, p):
                self.progress.emit(stage, detail, p * wiki_end)

            count = rag.build_knowledge_base(
                wiki_urls=self.wiki_urls or None,
                youtube_urls=None,  # Skip VLM — frames used for YOLO instead
                progress_callback=rag_progress,
            )

            # Phase 2: YouTube frame extraction + YOLO pseudo-labeling
            if has_yt:
                self._extract_and_label(wiki_end, yt_end)

            self.finished.emit(count)
        except Exception as e:
            import traceback
            logger.error(f"Knowledge base build failed: {traceback.format_exc()}")
            self.error.emit(str(e))

    def _extract_and_label(self, yt_start: float, yt_end: float):
        """Extract YouTube frames then pseudo-label with YOLO."""
        from gameml.knowledge.youtube import YouTubeKnowledge
        from gameml.vision.pseudo_labeler import PseudoLabeler

        # Step 1: Extract frames from YouTube videos
        yt = YouTubeKnowledge(profile_name=self.profile_name)
        yt_span = yt_end - yt_start

        def yt_progress(stage, detail, p):
            self.progress.emit(stage, detail, yt_start + yt_span * p)

        total_frames = yt.extract_frames_batch(self.youtube_urls, progress_cb=yt_progress)
        logger.info(f"YouTube frame extraction: {total_frames} frames")

        # Step 2: YOLO pseudo-labeling (yt_end - 100%)
        self.progress.emit("pseudo_label", "Starting YOLO pseudo-labeling...", yt_end)
        pl_span = 1.0 - yt_end

        def pl_progress(stage, detail, p):
            self.progress.emit(stage, detail, yt_end + pl_span * p)

        labeler = PseudoLabeler(
            profile_name=self.profile_name,
            model_path=self.yolo_model_path,
        )
        stats = labeler.generate(progress_cb=pl_progress)

        if stats.get("accepted", 0) > 0:
            logger.info(
                f"Pseudo-labeling: {stats['accepted']} frames, "
                f"{stats['train']} train / {stats['val']} val"
            )
        else:
            logger.info("Pseudo-labeling: no frames accepted")


class ProfileTab(QWidget):
    """CRUD interface for game profiles."""

    profile_selected = Signal(str)

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self._build_worker = None
        self._setup_ui()
        self._refresh_list()

    def _setup_ui(self):
        layout = QHBoxLayout(self)

        # Left: profile list
        left = QVBoxLayout()
        self.profile_list = QListWidget()
        self.profile_list.currentTextChanged.connect(self._on_select)
        left.addWidget(self.profile_list)

        btn_row = QHBoxLayout()
        self.btn_new = QPushButton("New")
        self.btn_delete = QPushButton("Delete")
        self.btn_new.clicked.connect(self._new_profile)
        self.btn_delete.clicked.connect(self._delete_profile)
        btn_row.addWidget(self.btn_new)
        btn_row.addWidget(self.btn_delete)
        left.addLayout(btn_row)

        layout.addLayout(left, 1)

        # Right: profile editor
        right = QVBoxLayout()
        form_group = QGroupBox("Profile Settings")
        form = QFormLayout(form_group)

        self.edit_name = QLineEdit()

        # Process detection row
        process_row = QHBoxLayout()
        self.combo_process = QComboBox()
        self.combo_process.setEditable(True)
        self.combo_process.setMinimumWidth(250)
        self.combo_process.currentTextChanged.connect(self._on_process_changed)
        self.btn_detect = QPushButton("Detect")
        self.btn_detect.setToolTip("Scan running processes with visible windows")
        self.btn_detect.clicked.connect(self._detect_processes)
        process_row.addWidget(self.combo_process, 1)
        process_row.addWidget(self.btn_detect)

        self.edit_window = QLineEdit()
        self.edit_window.setReadOnly(True)
        self.edit_window.setStyleSheet("color: #888;")
        self.detected_label = QLabel("")
        self.detected_label.setStyleSheet("color: #00cc66; font-size: 11px;")

        self.edit_yolo = QLineEdit()

        self.btn_browse_yolo = QPushButton("Browse...")
        self.btn_browse_yolo.clicked.connect(self._browse_yolo)

        yolo_row = QHBoxLayout()
        yolo_row.addWidget(self.edit_yolo)
        yolo_row.addWidget(self.btn_browse_yolo)

        form.addRow("Profile Name:", self.edit_name)
        form.addRow("Process:", process_row)
        form.addRow("", self.detected_label)
        form.addRow("Window Title:", self.edit_window)
        form.addRow("YOLO Model:", yolo_row)

        right.addWidget(form_group)

        # --- Knowledge Sources ---
        knowledge_group = QGroupBox("Knowledge Sources")
        kf = QVBoxLayout(knowledge_group)

        # Wiki URLs (multi-line, one per line)
        wiki_label = QLabel("Wiki URLs (one per line):")
        self.edit_wiki_urls = QTextEdit()
        self.edit_wiki_urls.setMaximumHeight(80)
        self.edit_wiki_urls.setPlaceholderText(
            "https://minecraft.wiki/w/Tutorials\n"
            "https://terraria.wiki.gg/wiki/Guide:Getting_started"
        )

        # YouTube URLs (multi-line, one per line)
        yt_label = QLabel("YouTube URLs (one per line):")
        self.edit_youtube_urls = QTextEdit()
        self.edit_youtube_urls.setMaximumHeight(80)
        self.edit_youtube_urls.setPlaceholderText(
            "https://www.youtube.com/watch?v=...\n"
            "https://youtu.be/..."
        )

        # Build button + progress
        build_row = QHBoxLayout()
        self.btn_build_kb = QPushButton("Build Knowledge Base")
        self.btn_build_kb.clicked.connect(self._build_knowledge_base)
        self.kb_progress = QProgressBar()
        self.kb_progress.setMaximumHeight(18)
        self.kb_progress.setVisible(False)
        self.kb_status = QLabel("")
        self.kb_status.setStyleSheet("font-size: 11px; color: #aaa;")
        build_row.addWidget(self.btn_build_kb)
        build_row.addWidget(self.kb_progress, 1)

        kf.addWidget(wiki_label)
        kf.addWidget(self.edit_wiki_urls)
        kf.addWidget(yt_label)
        kf.addWidget(self.edit_youtube_urls)
        kf.addLayout(build_row)
        kf.addWidget(self.kb_status)

        right.addWidget(knowledge_group)

        # --- Reward config ---
        reward_group = QGroupBox("Reward Configuration")
        reward_inner = QWidget()
        reward_form = QFormLayout(reward_inner)
        reward_form.setContentsMargins(4, 4, 4, 4)

        def _rspin(lo, hi, val, step=0.1, decimals=2):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setSingleStep(step)
            s.setDecimals(decimals)
            return s

        # Combat / Survival
        self.spin_hp_loss = _rspin(-100, 0, -1.0)
        self.spin_death = _rspin(-1000, 0, -50.0, 1.0)
        self.spin_task_reward = _rspin(0, 100, 10.0, 1.0)

        # Building / Crafting
        self.spin_new_item = _rspin(0, 50, 2.0)
        self.spin_inv_gain = _rspin(0, 10, 0.3)
        self.spin_inv_use = _rspin(0, 10, 0.1)
        self.spin_new_entity = _rspin(0, 50, 1.5)
        self.spin_building = _rspin(0, 50, 1.0)

        # Exploration / Activity
        self.spin_explore = _rspin(0, 10, 0.1)
        self.spin_idle = _rspin(-10, 0, -0.01)
        self.spin_long_idle = _rspin(-100, 0, -0.5)

        reward_form.addRow("HP Loss Penalty:", self.spin_hp_loss)
        reward_form.addRow("Death Penalty:", self.spin_death)
        reward_form.addRow("Task Complete:", self.spin_task_reward)
        reward_form.addRow("New Item Type:", self.spin_new_item)
        reward_form.addRow("Inventory Gain:", self.spin_inv_gain)
        reward_form.addRow("Inventory Use:", self.spin_inv_use)
        reward_form.addRow("New Entity Type:", self.spin_new_entity)
        reward_form.addRow("Building Placed:", self.spin_building)
        reward_form.addRow("Exploration:", self.spin_explore)
        reward_form.addRow("Idle Penalty:", self.spin_idle)
        reward_form.addRow("Long Idle (30+):", self.spin_long_idle)

        reward_scroll = QScrollArea()
        reward_scroll.setWidget(reward_inner)
        reward_scroll.setWidgetResizable(True)
        reward_scroll.setMaximumHeight(180)

        reward_layout = QVBoxLayout(reward_group)
        reward_layout.setContentsMargins(0, 0, 0, 0)
        reward_layout.addWidget(reward_scroll)

        right.addWidget(reward_group)

        self.btn_save = QPushButton("Save Profile")
        self.btn_save.clicked.connect(self._save_profile)
        right.addWidget(self.btn_save)
        right.addStretch()

        layout.addLayout(right, 2)

    # --- URL helpers --------------------------------------------------------

    def _get_wiki_urls(self) -> list:
        """Parse wiki URLs from the text edit (one per line)."""
        text = self.edit_wiki_urls.toPlainText().strip()
        if not text:
            return []
        return [u.strip() for u in text.splitlines() if u.strip()]

    def _get_youtube_urls(self) -> list:
        """Parse YouTube URLs from the text edit (one per line)."""
        text = self.edit_youtube_urls.toPlainText().strip()
        if not text:
            return []
        return [u.strip() for u in text.splitlines() if u.strip()]

    # --- Knowledge base build -----------------------------------------------

    def _build_knowledge_base(self):
        """Build knowledge base from wiki + YouTube URLs in background."""
        name = self.edit_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Error", "Save the profile first")
            return

        wiki_urls = self._get_wiki_urls()
        yt_urls = self._get_youtube_urls()

        if not wiki_urls and not yt_urls:
            QMessageBox.warning(self, "Error", "Add at least one Wiki or YouTube URL")
            return

        self.btn_build_kb.setEnabled(False)
        self.kb_progress.setVisible(True)
        self.kb_progress.setRange(0, 1000)
        self.kb_progress.setValue(0)
        self.kb_status.setText("Building knowledge base...")
        self.kb_status.setStyleSheet("font-size: 11px; color: #aaa;")

        self._build_worker = KnowledgeBuildWorker(
            profile_name=name,
            wiki_urls=wiki_urls,
            youtube_urls=yt_urls,
            yolo_model_path=self.edit_yolo.text().strip(),
        )
        self._build_worker.progress.connect(self._on_build_progress)
        self._build_worker.finished.connect(self._on_build_finished)
        self._build_worker.error.connect(self._on_build_error)
        self._build_worker.start()

    def _on_build_progress(self, stage: str, detail: str, progress: float):
        pct = int(progress * 100)
        self.kb_progress.setValue(int(progress * 1000))

        # Show error stages in red
        if "error" in stage:
            self.kb_status.setText(f"[{pct}%] {detail}")
            self.kb_status.setStyleSheet("font-size: 11px; color: #ff8800;")
        else:
            self.kb_status.setText(f"[{pct}%] {detail}")
            self.kb_status.setStyleSheet("font-size: 11px; color: #aaa;")

    def _on_build_finished(self, count: int):
        self.btn_build_kb.setEnabled(True)
        self.kb_progress.setVisible(False)
        if count > 0:
            self.kb_status.setText(f"Knowledge base built: {count} chunks")
            self.kb_status.setStyleSheet("font-size: 11px; color: #00cc66;")
        else:
            self.kb_status.setText("Build finished but 0 chunks. Check logs for errors.")
            self.kb_status.setStyleSheet("font-size: 11px; color: #ff8800;")

    def _on_build_error(self, msg: str):
        self.btn_build_kb.setEnabled(True)
        self.kb_progress.setVisible(False)
        self.kb_status.setText(f"Error: {msg}")
        self.kb_status.setStyleSheet("font-size: 11px; color: #ff4444;")

    # --- Process detection --------------------------------------------------

    def _detect_processes(self):
        self.combo_process.clear()
        self.detected_label.setText("Scanning...")

        try:
            processes = WindowManager.list_visible_processes()
        except Exception as e:
            self.detected_label.setText(f"Error: {e}")
            return

        seen = {}
        for exe, title, hwnd in processes:
            if exe not in seen or len(title) > len(seen[exe][1]):
                seen[exe] = (exe, title, hwnd)

        items = sorted(seen.values(), key=lambda x: x[0].lower())

        for exe, title, hwnd in items:
            display = f"{exe}  —  {title}"
            self.combo_process.addItem(display, userData=exe)

        self.detected_label.setText(f"{len(items)} processes detected")

    def _on_process_changed(self, text: str):
        idx = self.combo_process.currentIndex()
        if idx >= 0:
            proc_name = self.combo_process.itemData(idx)
        else:
            proc_name = text.split("  —  ")[0].strip() if "  —  " in text else text.strip()

        if not proc_name:
            return

        hwnd = WindowManager.find_window_by_process(proc_name)
        if hwnd:
            import ctypes
            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
            self.edit_window.setText(buf.value)
            self.detected_label.setText(f"Found: {proc_name} -> \"{buf.value}\"")
        else:
            self.edit_window.clear()
            self.detected_label.setText(f"{proc_name} - no window found")

    # --- Profile CRUD -------------------------------------------------------

    def _refresh_list(self):
        self.profile_list.clear()
        for name in self.config.list_profiles():
            self.profile_list.addItem(name)

    def _on_select(self, name: str):
        if not name:
            return
        profile = self.config.load_profile(name)
        if not profile:
            return

        self.edit_name.setText(profile.name)
        self.edit_window.setText(profile.window_title)
        self.edit_yolo.setText(profile.yolo_model_path)
        rc = profile.reward_config

        if profile.process_name:
            self.combo_process.setCurrentText(profile.process_name)
        else:
            self.combo_process.setCurrentText("")

        # Wiki URLs
        urls = profile.wiki_urls or []
        # Backward compat: if old single wiki_url exists
        if not urls and profile.wiki_url:
            urls = [profile.wiki_url]
        self.edit_wiki_urls.setPlainText("\n".join(urls))

        # YouTube URLs
        self.edit_youtube_urls.setPlainText("\n".join(profile.youtube_urls or []))

        self.spin_hp_loss.setValue(rc.get("hp_loss_penalty", -1.0))
        self.spin_task_reward.setValue(rc.get("task_complete_reward", 10.0))
        self.spin_death.setValue(rc.get("death_penalty", -50.0))
        self.spin_new_item.setValue(rc.get("new_item_type_reward", 2.0))
        self.spin_inv_gain.setValue(rc.get("inventory_gain_reward", 0.3))
        self.spin_inv_use.setValue(rc.get("inventory_loss_reward", 0.1))
        self.spin_new_entity.setValue(rc.get("new_entity_type_reward", 1.5))
        self.spin_building.setValue(rc.get("building_placed_reward", 1.0))
        self.spin_explore.setValue(rc.get("exploration_reward", 0.1))
        self.spin_idle.setValue(rc.get("idle_penalty", -0.01))
        self.spin_long_idle.setValue(rc.get("long_idle_penalty", -0.5))

        # Show KB status
        kb_path = os.path.join("data", name, "faiss", "index.faiss")
        if os.path.exists(kb_path):
            self.kb_status.setText("Knowledge base exists")
            self.kb_status.setStyleSheet("font-size: 11px; color: #00cc66;")
        else:
            self.kb_status.setText("No knowledge base yet")
            self.kb_status.setStyleSheet("font-size: 11px; color: #aaa;")

        self.profile_selected.emit(name)

    def _new_profile(self):
        self.edit_name.clear()
        self.edit_window.clear()
        self.combo_process.setCurrentText("")
        self.edit_yolo.setText("models/yolov8n.pt")
        self.edit_wiki_urls.clear()
        self.edit_youtube_urls.clear()
        self.detected_label.clear()
        self.kb_status.clear()
        self.edit_name.setFocus()

    def _delete_profile(self):
        name = self.edit_name.text().strip()
        if not name:
            return
        reply = QMessageBox.question(self, "Delete", f"Delete profile '{name}'?")
        if reply == QMessageBox.Yes:
            path = f"profiles/{name}.json"
            if os.path.exists(path):
                os.remove(path)
            self._refresh_list()

    def _save_profile(self):
        name = self.edit_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Error", "Profile name is required")
            return

        idx = self.combo_process.currentIndex()
        if idx >= 0 and self.combo_process.itemData(idx):
            proc_name = self.combo_process.itemData(idx)
        else:
            raw = self.combo_process.currentText().strip()
            proc_name = raw.split("  —  ")[0].strip() if "  —  " in raw else raw

        # Merge GUI values into existing reward_config (preserves all keys)
        existing_profile = self.config.load_profile(name)
        reward_cfg = dict(existing_profile.reward_config) if existing_profile else {}
        reward_cfg["hp_loss_penalty"] = self.spin_hp_loss.value()
        reward_cfg["task_complete_reward"] = self.spin_task_reward.value()
        reward_cfg["death_penalty"] = self.spin_death.value()
        reward_cfg["new_item_type_reward"] = self.spin_new_item.value()
        reward_cfg["inventory_gain_reward"] = self.spin_inv_gain.value()
        reward_cfg["inventory_loss_reward"] = self.spin_inv_use.value()
        reward_cfg["new_entity_type_reward"] = self.spin_new_entity.value()
        reward_cfg["building_placed_reward"] = self.spin_building.value()
        reward_cfg["exploration_reward"] = self.spin_explore.value()
        reward_cfg["idle_penalty"] = self.spin_idle.value()
        reward_cfg["long_idle_penalty"] = self.spin_long_idle.value()

        profile = GameProfile(
            name=name,
            window_title=self.edit_window.text().strip(),
            process_name=proc_name,
            yolo_model_path=self.edit_yolo.text().strip(),
            wiki_urls=self._get_wiki_urls(),
            youtube_urls=self._get_youtube_urls(),
            reward_config=reward_cfg,
        )
        self.config.save_profile(profile)
        self._refresh_list()
        QMessageBox.information(self, "Saved", f"Profile '{name}' saved")

    def _browse_yolo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Model", "models/", "PyTorch (*.pt)"
        )
        if path:
            self.edit_yolo.setText(path)
