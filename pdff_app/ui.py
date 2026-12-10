import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from . import APP_VERSION
from .workflow import exam_folders, export_results, load_qus_csv, predict_exam, read_qus, scan_exam


MODEL_NAMES = {"bmode": "B-mode", "qus": "B-mode＋TAI＋TSI"}
CHECKED = Qt.CheckState.Checked
UNCHECKED = Qt.CheckState.Unchecked


class Worker(QThread):
    progress = Signal(int, int, str)
    value = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, action, parent):
        super().__init__(parent)
        self.action = action

    def run(self):
        try:
            self.action(self)
        except InterruptedError:
            self.cancelled.emit()
        except (OSError, UnicodeError):
            self.failed.emit("無法讀取所選檔案或資料夾，請確認格式和存取權限。")
        except ValueError as error:
            self.failed.emit(str(error))
        except Exception:
            self.failed.emit("執行遇到錯誤，請檢查模型權重、依賴套件及輸入。")


class MainWindow(QMainWindow):
    def __init__(self, models_dir: Path, device: str):
        super().__init__()
        self.setWindowTitle(f"PDFF 估計工具 {APP_VERSION}")
        self.resize(1180, 780)
        self.setMinimumSize(940, 660)
        self.models_dir = models_dir
        self.device = device
        self.folder = self.qus_csv = None
        self.worker = None
        self.exams = []
        self.results = {}
        self.rows = {}
        self.review_labels = {}
        self.checked_qus = {}
        self.frame_choices = {}
        self.previews = {}
        self.all_checks = {}
        self.closing = False
        self._build()
        self._mode_changed()

    def _build(self):
        self.root = QWidget()
        self.setCentralWidget(self.root)
        page = QVBoxLayout(self.root)
        page.setContentsMargins(22, 16, 22, 16)
        page.setSpacing(12)
        title = QLabel("肝臟 PDFF 估計")
        title.setObjectName("title")
        heading = QHBoxLayout()
        heading.addWidget(title)
        heading.addStretch()
        self.latest = QLabel()
        self.latest.setObjectName("result")
        self.latest.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.latest.setMinimumWidth(250)
        heading.addWidget(self.latest)
        page.addLayout(heading)
        description = QLabel("院內研究試用   ·   每個資料夾代表一次檢查")
        description.setObjectName("description")
        page.addWidget(description)

        self.inputs = QGroupBox("資料與模型")
        form = QFormLayout(self.inputs)
        options = QHBoxLayout()
        self.mode = QComboBox()
        for key, name in MODEL_NAMES.items():
            self.mode.addItem(name, key)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.batch = QCheckBox("批次模式")
        self.batch.toggled.connect(self._mode_changed)
        options.addWidget(self.mode)
        options.addWidget(self.batch)
        options.addStretch()
        form.addRow("預測模型", options)

        self.path_view = QLineEdit()
        self.path_view.setReadOnly(True)
        self.path_view.setPlaceholderText("包含 PNG、JPG 或 DICOM 的資料夾")
        self.folder_button = QPushButton("選擇資料夾")
        self.folder_button.clicked.connect(self._choose_folder)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.path_view, 1)
        folder_row.addWidget(self.folder_button)
        form.addRow("檢查資料", folder_row)

        self.qus_widget = QWidget()
        qus_row = QHBoxLayout(self.qus_widget)
        qus_row.setContentsMargins(0, 0, 0, 0)
        self.tai, self.tsi = QLineEdit(), QLineEdit()
        self.tai.textEdited.connect(self._clear_predictions)
        self.tsi.textEdited.connect(self._clear_predictions)
        self.tai.setPlaceholderText("本次檢查的平均 TAI")
        self.tsi.setPlaceholderText("本次檢查的平均 TSI")
        qus_row.addWidget(QLabel("TAI"))
        qus_row.addWidget(self.tai)
        qus_row.addWidget(QLabel("TSI"))
        qus_row.addWidget(self.tsi)
        form.addRow(self.qus_widget)

        self.csv_widget = QWidget()
        csv_row = QHBoxLayout(self.csv_widget)
        csv_row.setContentsMargins(0, 0, 0, 0)
        self.csv_view = QLineEdit()
        self.csv_view.setReadOnly(True)
        self.csv_view.setPlaceholderText("UTF-8 CSV：exam_id, tai, tsi")
        csv_button = QPushButton("選擇 QUS CSV")
        csv_button.clicked.connect(self._choose_csv)
        csv_row.addWidget(self.csv_view)
        csv_row.addWidget(csv_button)
        form.addRow(self.csv_widget)
        page.addWidget(self.inputs)

        controls = QHBoxLayout()
        self.scan_button = QPushButton("檢查影像")
        self.scan_button.clicked.connect(self._scan)
        self.predict_button = QPushButton("開始預測")
        self.predict_button.setObjectName("primary")
        self.predict_button.clicked.connect(self._predict)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self._cancel)
        self.export_button = QPushButton("匯出 CSV")
        self.export_button.clicked.connect(self._export)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        controls.addWidget(self.scan_button)
        controls.addWidget(self.predict_button)
        controls.addWidget(self.cancel_button)
        controls.addWidget(self.progress, 1)
        controls.addWidget(self.export_button)
        page.addLayout(controls)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["檢查／影像", "狀態", "採用影像", "估計 PDFF", "說明"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setColumnWidth(0, 255)
        self.tree.setColumnWidth(1, 90)
        self.tree.setColumnWidth(2, 95)
        self.tree.setColumnWidth(3, 100)
        self.tree.header().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.tree.currentItemChanged.connect(self._show_selected)
        self.tree.itemChanged.connect(self._check_changed)

        preview = QGroupBox("所選影像")
        preview_layout = QVBoxLayout(preview)
        self.original = self._preview_frame(preview_layout, "原始影像")
        self.processed = self._preview_frame(preview_layout, "模型實際輸入")
        self.frame_button = QPushButton("選擇 DICOM 代表幀")
        self.frame_button.clicked.connect(self._choose_frame)
        self.frame_button.setEnabled(False)
        preview_layout.addWidget(self.frame_button)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.tree)
        split.addWidget(preview)
        split.setSizes([810, 330])
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        page.addWidget(split, 1)

        self.footer = QLabel()
        page.addWidget(self.footer)
        settings = self.menuBar().addMenu("設定")
        choose_models = settings.addAction("變更模型資料夾")
        choose_models.triggered.connect(self._choose_models)
        self.choose_models = choose_models
        self.statusBar().showMessage("選擇一個資料夾開始。")
        self._refresh()
        self.root.setStyleSheet(STYLE)

    @staticmethod
    def _preview_frame(layout, caption):
        layout.addWidget(QLabel(caption))
        label = QLabel("選擇一張影像")
        label.setObjectName("preview")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumSize(222, 150)
        layout.addWidget(label, 1)
        return label

    def _refresh(self):
        busy = self.worker is not None
        self.inputs.setEnabled(not busy)
        self.tree.setEnabled(not busy)
        self.choose_models.setEnabled(not busy)
        self.scan_button.setEnabled(not busy and self.folder is not None)
        self.predict_button.setEnabled(not busy and bool(self.exams))
        self.export_button.setEnabled(not busy and bool(self.results))
        self.cancel_button.setEnabled(busy)
        self.footer.setText(f"推論裝置  {self.device.upper()}    模型資料夾  {self.models_dir.name}")
        self.footer.setToolTip(str(self.models_dir))
        selected = self._selection()
        self.frame_button.setEnabled(not busy and selected is not None
                                     and selected.info is not None and selected.info.frames > 1)

    def _mode_changed(self):
        batch = self.batch.isChecked()
        qus = self.mode.currentData() == "qus"
        self.qus_widget.setVisible(qus and not batch)
        self.csv_widget.setVisible(qus and batch)
        self.folder_button.setText("選擇批次上層資料夾" if batch else "選擇單一檢查資料夾")
        if getattr(self, "last_batch", False) != batch:
            self.folder = None
            self.path_view.clear()
            self.frame_choices.clear()
            self._clear_qus_entries()
        self.last_batch = batch
        self._reset_review()

    def _reset_review(self):
        self.exams.clear()
        self.results.clear()
        self.rows.clear()
        self.review_labels.clear()
        self.checked_qus.clear()
        self.previews.clear()
        self.all_checks.clear()
        self.tree.clear()
        self.latest.clear()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._refresh()

    def _choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, self.folder_button.text())
        if path:
            self.folder = Path(path)
            self.path_view.setText(path)
            self.frame_choices.clear()
            self._clear_qus_entries()
            self._reset_review()

    def _clear_qus_entries(self):
        self.qus_csv = None
        self.csv_view.clear()
        self.tai.clear()
        self.tsi.clear()

    def _check_changed(self, item, column):
        if column == 0 and item.parent() is not None:
            self._clear_predictions()

    def _clear_predictions(self, *_args):
        if not self.results:
            return
        self.results.clear()
        self.latest.clear()
        for exam_id, row in self.rows.items():
            status, explanation = self.review_labels[exam_id]
            row.setText(1, status)
            row.setText(2, "")
            row.setText(3, "")
            row.setText(4, explanation)
            row.setToolTip(4, explanation)
        self.statusBar().showMessage("輸入已變更，請重新預測。")
        self._refresh()

    def _choose_csv(self):
        file, _ = QFileDialog.getOpenFileName(self, "讀取 QUS", filter="CSV (*.csv)")
        if file:
            self.qus_csv = Path(file)
            self.csv_view.setText(file)
            self._reset_review()

    def _choose_models(self):
        path = QFileDialog.getExistingDirectory(self, "選擇模型資料夾", str(self.models_dir))
        if path:
            self.models_dir = Path(path)
            self._reset_review()

    def _start(self, action, on_value):
        self.worker = Worker(action, self)
        self.worker.progress.connect(self._show_progress)
        self.worker.value.connect(on_value)
        self.worker.failed.connect(lambda message: QMessageBox.warning(self, "無法執行", message))
        self.worker.cancelled.connect(lambda: self.statusBar().showMessage("已取消，保留已完成的項目。"))
        self.worker.finished.connect(self._finished)
        self._refresh()
        self.worker.start()

    def _finished(self):
        self.worker.deleteLater()
        self.worker = None
        self._refresh()
        if self.closing:
            self.close()

    def _cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.statusBar().showMessage("正在取消…")

    def _show_progress(self, done, total, message):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.statusBar().showMessage(message)

    def _scan(self, preserve_checks=False):
        folder, batch = self.folder, self.batch.isChecked()
        qus_batch = batch and self.mode.currentData() == "qus"
        csv_path = self.qus_csv
        choices = self.frame_choices.copy()
        omitted = {
            path for path, row in self.all_checks.items() if row.checkState(0) == UNCHECKED
        } if preserve_checks else set()
        self._reset_review()

        def work(worker):
            folders = exam_folders(folder, batch)
            qus = load_qus_csv(csv_path) if qus_batch and csv_path else {}
            for index, exam_folder in enumerate(folders, 1):
                worker.progress.emit(index - 1, len(folders), f"檢查影像 {index}／{len(folders)}")
                exam = scan_exam(exam_folder, choices, worker.isInterruptionRequested)
                worker.value.emit((exam, omitted, qus.get(exam.exam_id), qus_batch))
            worker.progress.emit(len(folders), len(folders), "影像檢查完成。請確認選用的影像。")

        self._start(work, self._add_exam)

    def _add_exam(self, payload):
        exam, omitted, qus, qus_batch = payload
        self.exams.append(exam)
        self.checked_qus[exam.exam_id] = qus
        valid = sum(not item.problem for item in exam.frames)
        pending = sum(item.needs_frame for item in exam.frames)
        status = "待確認" if pending else ("可預測" if valid else "未就緒")
        if exam.problem:
            status = "未就緒"
        label = exam.problem or f"{valid} 張可用／{len(exam.frames)} 個檔案"
        if qus_batch:
            if isinstance(qus, tuple):
                label += f"｜TAI {qus[0]:g}，TSI {qus[1]:g}"
            elif not exam.problem:
                status = "未就緒"
                label += "｜" + (qus or "沒有配對的 TAI 與 TSI")
        row = QTreeWidgetItem(self.tree, [exam.exam_id, status, "", "", label])
        row.setToolTip(4, label)
        self.rows[exam.exam_id] = row
        self.review_labels[exam.exam_id] = status, label
        first_preview = None
        for item in exam.frames:
            image_row = QTreeWidgetItem(row, [
                item.path.name, "待確認" if item.problem else "可用", "", "",
                item.problem or (f"代表幀 {item.frame + 1}／{item.info.frames}" if item.frame is not None else ""),
            ])
            image_row.setData(0, Qt.ItemDataRole.UserRole, item.path)
            image_row.setToolTip(4, item.problem)
            self.previews[item.path] = item
            if not item.problem or item.needs_frame:
                image_row.setCheckState(0, UNCHECKED if item.path in omitted else CHECKED)
                self.all_checks[item.path] = image_row
            if first_preview is None and item.original_preview:
                first_preview = image_row
        if not self.batch.isChecked():
            row.setExpanded(True)
            if first_preview is not None:
                self.tree.setCurrentItem(first_preview)

    def _selection(self):
        row = self.tree.currentItem()
        return self.previews.get(row.data(0, Qt.ItemDataRole.UserRole)) if row else None

    def _show_selected(self, *_args):
        item = self._selection()
        captions = ("選擇一張影像", "選擇一張影像")
        images = (b"", b"")
        if item is not None:
            images = item.original_preview, item.model_preview
            captions = "原圖無法顯示", item.problem or "無模型輸入"
        for widget, encoded, caption in zip((self.original, self.processed), images, captions):
            widget.clear()
            if encoded:
                pixmap = QPixmap()
                pixmap.loadFromData(encoded)
                widget.setPixmap(pixmap.scaled(
                    widget.width() - 8, widget.height() - 8,
                    Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
                ))
            else:
                widget.setText(caption)
        self._refresh()

    def _choose_frame(self):
        item = self._selection()
        if item is None or item.info is None:
            return
        frame, accepted = QInputDialog.getInt(
            self, "選擇 DICOM 代表幀", f"幀編號（1–{item.info.frames}）",
            (item.frame or 0) + 1, 1, item.info.frames,
        )
        if accepted:
            self.frame_choices[item.path] = frame - 1
            self._scan(preserve_checks=True)

    def _predict(self):
        exams, mode, batch = tuple(self.exams), self.mode.currentData(), self.batch.isChecked()
        chosen = {path for path, item in self.all_checks.items() if item.checkState(0) == CHECKED}
        directory, device = self.models_dir, self.device
        qus_by_exam = self.checked_qus.copy()
        if mode == "qus" and batch and self.qus_csv is None:
            QMessageBox.warning(self, "需要 QUS", "請選擇含有 TAI 與 TSI 的 CSV。")
            return
        try:
            single_qus = read_qus(self.tai.text(), self.tsi.text()) if mode == "qus" and not batch else None
        except ValueError as error:
            QMessageBox.warning(self, "需要 QUS", str(error))
            return
        self.results.clear()
        self.latest.clear()
        for row in self.rows.values():
            row.setText(1, "等待預測")
            row.setText(2, "")
            row.setText(3, "")
            row.setText(4, "")

        def work(worker):
            from .models import Predictor

            worker.progress.emit(0, len(exams), "載入模型權重…")
            predictor = Predictor(directory, mode, device)
            for index, exam in enumerate(exams, 1):
                if worker.isInterruptionRequested():
                    raise InterruptedError
                worker.progress.emit(index - 1, len(exams), f"預測 {index}／{len(exams)}")
                values = qus_by_exam.get(exam.exam_id) if batch else single_qus
                result = predict_exam(exam, chosen, predictor, values, worker.isInterruptionRequested)
                worker.value.emit(result)
            worker.progress.emit(len(exams), len(exams), "預測完成。")

        self._start(work, self._update_result)

    def _update_result(self, result):
        self.results[result.exam_id] = result
        row = self.rows[result.exam_id]
        row.setText(1, result.status)
        row.setText(2, str(result.used))
        row.setText(3, f"{result.pdff_percent:.2f}%" if result.pdff_percent is not None else "")
        row.setText(4, result.message)
        row.setToolTip(4, result.message)
        if not self.batch.isChecked() and result.pdff_percent is not None:
            self.latest.setText(f"估計 PDFF   {result.pdff_percent:.2f}%")

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "儲存結果", "pdff_results.csv", "CSV (*.csv)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if path:
            try:
                export_results(Path(path), list(self.results.values()))
            except FileExistsError:
                QMessageBox.warning(self, "檔案已存在", "請選擇新的檔名。")
            except OSError:
                QMessageBox.warning(self, "匯出失敗", "無法寫入目前的儲存位置。")
            else:
                self.statusBar().showMessage("已匯出預測結果。")

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
            self.closing = True
            self._cancel()
        else:
            event.accept()


def apply_application_style(app: QApplication):
    app.setStyle("Fusion")
    if sys.platform == "win32":
        app.setFont(QFont("Microsoft JhengHei UI", 10))


def run(models_dir: Path, device: str):
    app = QApplication(sys.argv[:1])
    apply_application_style(app)
    window = MainWindow(models_dir, device)
    window.show()
    return app.exec()


STYLE = """
QWidget { font-size: 14px; color: #182c38; }
QLabel#title { font-size: 31px; font-weight: 700; color: #153e53; }
QLabel#result { font-size: 23px; font-weight: 700; color: #176b68; }
QLabel#description { color: #526972; }
QLabel#preview { background: #eaf0f2; border-radius: 4px; color: #3e575f; padding: 4px; }
QGroupBox { font-weight: 600; border: 1px solid #b5c9d0; border-radius: 6px; margin-top: 10px; padding: 11px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
QPushButton { padding: 5px 13px; }
QPushButton#primary { background: #176b68; color: white; border: 1px solid #155e5c;
    border-radius: 4px; padding: 5px 15px; font-weight: 600; }
QPushButton#primary:hover { background: #125957; }
QPushButton#primary:disabled { background: #dbe5e5; color: #5a7072; border-color: #c9d7d8; }
"""
