import sys
import os
import time
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFileDialog, QMessageBox, QFrame, QGraphicsDropShadowEffect, QScrollArea, QGraphicsOpacityEffect,
    QSlider, QSizePolicy
)
from PyQt6.QtGui import QPixmap, QImage, QIcon, QPainter, QPainterPath, QFontMetrics
from PyQt6.QtCore import QSize
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
import cv2
import numpy as np

from detection import Detector


class VideoThread(QThread):
    frame_updated = pyqtSignal(np.ndarray)
    position_changed = pyqtSignal(int)  # ms
    duration_known = pyqtSignal(int)    # ms

    def __init__(self, detector: Detector, source=0):
        super().__init__()
        self.detector = detector
        self.source = source
        self._running = False
        self.recording = False
        self.writer = None
        self._frame_size = None
        self._fps = 30

    def run(self):
        self.cap = cv2.VideoCapture(self.source)
        cap = self.cap
        if not cap.isOpened():
            return
        # determine fps and size
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps and fps > 1:
                self._fps = int(fps)
        except Exception:
            self._fps = 30
        # try to compute duration if available
        try:
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if frame_count and self._fps and self._fps > 0:
                duration_ms = int((frame_count / float(self._fps)) * 1000)
                self.duration_known.emit(duration_ms)
        except Exception:
            pass

        self._running = True
        self._paused = False
        while self._running:
            if self._paused:
                time.sleep(0.05)
                # still emit position if possible
                try:
                    pos = int(cap.get(cv2.CAP_PROP_POS_MSEC))
                    self.position_changed.emit(pos)
                except Exception:
                    pass
                continue

            ret, frame = cap.read()
            if not ret:
                break
            annotated = self.detector.process_frame(frame)
            self.frame_updated.emit(annotated)
            # emit position
            try:
                pos = int(cap.get(cv2.CAP_PROP_POS_MSEC))
                self.position_changed.emit(pos)
            except Exception:
                pass
            # write if recording
            if self.recording and self.writer is not None:
                try:
                    self.writer.write(annotated)
                except Exception:
                    pass
            # small sleep to reduce CPU usage
            time.sleep(0.02)
        # release writer if active
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception:
                pass
            self.writer = None
            self.recording = False
        cap.release()
        self.cap = None

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def set_position(self, ms: int):
        try:
            if getattr(self, 'cap', None) is not None:
                # OpenCV expects milliseconds
                self.cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
        except Exception:
            pass

    def stop(self):
        self._running = False
        self.wait()

    def start_recording(self, output_path: str):
        # create writer based on current frame size and fps
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # try to get frame size from a next frame; otherwise user should ensure video source available
        # we will fallback to 1280x720 if unknown
        if self._frame_size is None:
            self._frame_size = (1280, 720)
        try:
            self.writer = cv2.VideoWriter(output_path, fourcc, float(self._fps), self._frame_size)
            self.recording = True
        except Exception as e:
            self.writer = None
            self.recording = False
            raise

    def stop_recording(self):
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception:
                pass
        self.writer = None
        self.recording = False


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('YOLO Detector — Beloretsk')
        self.detector = Detector()
        self.video_thread = None
        self.recording = False
        self._last_recording_path = None
        self.current_frame = None
        self.media_list = []  # list of (path, kind)
        self.current_index = -1

        self._build_ui()

    def _build_ui(self):
        # empty preview label (logo will indicate empty state)
        self.image_label = QLabel('')
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # give a comfortable minimum size but allow expansion so controls don't overlap
        # increase vertical size by 1.5x (540 * 1.5 = 810)
        self.image_label.setMinimumSize(960, 810)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # left-side folder menu and thumbnails
        self.left_menu = QFrame()
        self.left_menu.setObjectName('leftMenu')
        self.left_menu.setFixedWidth(260)
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(8)

        self.folder_btn = QPushButton('Выбрать папку')
        self.folder_btn.clicked.connect(self.select_folder)
        left_layout.addWidget(self.folder_btn)

        # scroll area for thumbnails
        self.thumb_scroll = QScrollArea()
        self.thumb_scroll.setWidgetResizable(True)
        # avoid horizontal scrollbar
        try:
            self.thumb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        except Exception:
            pass
        self.thumb_container = QWidget()
        # ensure container width fits into left menu and prevents horizontal scrollbar
        try:
            self.thumb_container.setMinimumWidth(240)
        except Exception:
            pass
        self.thumb_layout = QVBoxLayout()
        self.thumb_layout.setContentsMargins(0,0,0,0)
        self.thumb_layout.setSpacing(8)
        self.thumb_container.setLayout(self.thumb_layout)
        self.thumb_scroll.setWidget(self.thumb_container)
        left_layout.addWidget(self.thumb_scroll)

        left_layout.addStretch()
        self.left_menu.setLayout(left_layout)

        # container with improved glass effect
        self.preview_container = QFrame()
        # allow preview container to grow vertically so controls sit below the video
        self.preview_container.setMinimumSize(960, 810)
        self.preview_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.preview_container.setObjectName('previewContainer')
        preview_layout = QVBoxLayout()
        # reduce top padding so preview sits higher
        preview_layout.setContentsMargins(6, 4, 6, 6)
        # logo above preview to raise it visually
        self.logo_label = QLabel()
        self.logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_path = os.path.join(os.path.dirname(__file__), 'RRRR.png')
        if os.path.exists(logo_path):
            lpix = QPixmap(logo_path).scaled(140, 140, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.logo_label.setPixmap(lpix)
            # reduce prominence with opacity
            try:
                opacity = QGraphicsOpacityEffect(self.logo_label)
                opacity.setOpacity(0.28)
                self.logo_label.setGraphicsEffect(opacity)
            except Exception:
                pass
        # center logo to reduce excessive top whitespace
        preview_layout.addWidget(self.logo_label, alignment=Qt.AlignmentFlag.AlignHCenter)
        preview_layout.addWidget(self.image_label)
        # navigation buttons overlay (will be placed above preview)
        nav_layout = QHBoxLayout()
        self.prev_btn = QPushButton('<')
        self.next_btn = QPushButton('>')
        self.prev_btn.setFixedSize(44, 44)
        self.next_btn.setFixedSize(44, 44)
        self.prev_btn.clicked.connect(self.previous_media)
        self.next_btn.clicked.connect(self.next_media)
        nav_layout.addWidget(self.prev_btn, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        nav_layout.addStretch()
        nav_layout.addWidget(self.next_btn, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        preview_layout.addLayout(nav_layout)

        # video control bar
        self.video_controls = QFrame()
        vc_layout = QHBoxLayout()
        self.play_btn = QPushButton('Play')
        self.stop_btn = QPushButton('Stop')
        self.back10_btn = QPushButton('-10s')
        self.forward10_btn = QPushButton('+10s')
        self.progress_slider = QSlider(Qt.Orientation.Horizontal)
        self.progress_slider.setEnabled(False)
        # volume button + vertical popup slider (like typical media players)
        self.volume_btn = QPushButton('\uD83D\uDD0A')
        self.volume_btn.setFixedSize(30, 30)
        # hidden popup frame containing vertical slider
        self.volume_popup = QFrame()
        vpop_layout = QVBoxLayout()
        vpop_layout.setContentsMargins(6, 6, 6, 6)
        vpop_layout.setSpacing(0)
        self.volume_vslider = QSlider(Qt.Orientation.Vertical)
        self.volume_vslider.setRange(0, 100)
        self.volume_vslider.setValue(80)
        self.volume_vslider.setFixedHeight(120)
        vpop_layout.addWidget(self.volume_vslider)
        self.volume_popup.setLayout(vpop_layout)
        self.volume_popup.setVisible(False)

        vc_layout.addWidget(self.back10_btn)
        vc_layout.addWidget(self.play_btn)
        vc_layout.addWidget(self.stop_btn)
        vc_layout.addWidget(self.forward10_btn)
        vc_layout.addWidget(self.progress_slider)
        # place volume button and hidden popup (popup sits in layout but hidden)
        vc_layout.addWidget(self.volume_btn)
        vc_layout.addWidget(self.volume_popup)
        self.video_controls.setLayout(vc_layout)
        self.video_controls.setVisible(False)
        # connect control actions
        self.play_btn.clicked.connect(self._play_pause_clicked)
        self.stop_btn.clicked.connect(self._stop_clicked)
        self.back10_btn.clicked.connect(lambda: self._seek_by(-10000))
        self.forward10_btn.clicked.connect(lambda: self._seek_by(10000))
        self.progress_slider.sliderReleased.connect(self._on_progress_released)
        self.volume_btn.clicked.connect(lambda: self.volume_popup.setVisible(not self.volume_popup.isVisible()))

        preview_layout.addWidget(self.video_controls)
        self.preview_container.setLayout(preview_layout)

        # recording indicator (hidden by default): blinking red dot + duration
        self.rec_dot = QLabel('')
        self.rec_dot.setObjectName('recDot')
        self.rec_dot.setVisible(False)
        self.rec_time_label = QLabel('00:00')
        self.rec_time_label.setObjectName('recTime')
        self.rec_time_label.setVisible(False)

        # timers for blink and duration
        self._rec_blink_timer = QTimer(self)
        self._rec_blink_timer.timeout.connect(self._on_blink)
        self._rec_time_timer = QTimer(self)
        self._rec_time_timer.timeout.connect(self._update_rec_time)
        self._record_start_ts = None


        # buttons
        self.load_model_btn = QPushButton('Загрузить модель')
        self.open_image_btn = QPushButton('Открыть фото')
        self.open_video_btn = QPushButton('Открыть видео')
        self.start_live_btn = QPushButton('Запустить live')
        self.save_snapshot_btn = QPushButton('Сохранить запись')

        # connect
        self.load_model_btn.clicked.connect(self.load_model)
        self.open_image_btn.clicked.connect(self.open_image)
        self.open_video_btn.clicked.connect(self.open_video)
        self.start_live_btn.clicked.connect(self.toggle_live)
        self.save_snapshot_btn.clicked.connect(self.save_recording)

        top_buttons = QHBoxLayout()
        top_buttons.addWidget(self.load_model_btn)
        top_buttons.addWidget(self.open_image_btn)
        top_buttons.addWidget(self.open_video_btn)
        top_buttons.addWidget(self.start_live_btn)
        top_buttons.addWidget(self.save_snapshot_btn)
        top_buttons.addStretch()
        top_buttons.addWidget(self.rec_dot)
        top_buttons.addWidget(self.rec_time_label)

        # main layout: left menu + preview area
        main_h = QHBoxLayout()
        left_frame_wrapper = QVBoxLayout()
        left_frame_wrapper.addWidget(self.left_menu)
        # left column fixed-ish, right column expands to fill space
        main_h.addLayout(left_frame_wrapper, 0)
        right_v = QVBoxLayout()
        right_v.addLayout(top_buttons)
        # make preview container take most vertical space so controls appear below
        right_v.addWidget(self.preview_container, 1, alignment=Qt.AlignmentFlag.AlignCenter)
        main_h.addLayout(right_v, 1)

        layout = QVBoxLayout()
        # ensure consistent left/right/top/bottom padding
        layout.setContentsMargins(12, 8, 12, 12)
        layout.addLayout(main_h)

        # no static background: preview will show live/video/photo

        # Apply Liquid Glass-like style
        self.setStyleSheet(r"""
        QWidget {
            background: qlineargradient(x1:0 y1:0, x2:1 y2:1, stop:0 rgba(40,42,44,1), stop:1 rgba(64,66,70,1));
            color: #d9d9d9;
            font-family: -apple-system, 'Helvetica Neue', Arial;
        }
        QFrame#previewContainer {
            background: rgba(255,255,255,0.03);
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.06);
        }
        QFrame#leftMenu {
            background: rgba(180,180,180,0.02);
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.02);
        }
        QLabel#previewLabel {
            background: transparent;
        }
        QLabel#recDot {
            background: rgba(220,20,60,1);
            min-width: 12px;
            min-height: 12px;
            max-width: 12px;
            max-height: 12px;
            border-radius: 6px;
        }
        QLabel#recTime {
            color: #ffb3b3;
            padding-left: 8px;
        }
        QFrame#leftMenu QPushButton {
            background: rgba(255,255,255,0.02);
            border: 1px solid rgba(255,255,255,0.03);
            border-radius: 10px;
            padding: 6px;
            color: #e6e6e6;
            text-align: left;
        }
        QPushButton#thumbButton {
            background: rgba(255,255,255,0.02);
            border: 1px solid rgba(255,255,255,0.03);
            border-radius: 10px;
            padding: 6px;
            color: #dddddd;
        }
        QPushButton#thumbButton:hover {
            background: rgba(255,255,255,0.04);
        }
        QPushButton {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.06);
            padding: 8px 14px;
            border-radius: 10px;
        }
        QPushButton:hover {
            background: rgba(255,255,255,0.06);
        }
        /* Liquid glass scrollbar for thumbnail area */
        QScrollBar:vertical {
            background: transparent;
            width: 12px;
            margin: 12px 4px 12px 4px;
        }
        QScrollBar::handle:vertical {
            background: rgba(255,255,255,0.06);
            min-height: 24px;
            border-radius: 6px;
            border: 1px solid rgba(255,255,255,0.04);
        }
        QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
        QScrollArea {
            background: transparent;
            border: none;
        }
        QSlider::groove:horizontal { height: 8px; background: rgba(255,255,255,0.14); border-radius: 4px; }
        QSlider::handle:horizontal { background: rgba(255,255,255,1); width: 14px; border-radius: 7px; border: 1px solid rgba(0,0,0,0.12); }
        QSlider::groove:vertical { width: 8px; background: rgba(255,255,255,0.14); border-radius: 4px; }
        QSlider::handle:vertical { background: rgba(255,255,255,1); height: 14px; border-radius: 7px; border: 1px solid rgba(0,0,0,0.12); }
        """)
        self.image_label.setObjectName('previewLabel')

        # removed drop shadow to keep controls and preview crisp per design

        self.setLayout(layout)

    def load_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, 'Выберите доверенный файл весов', '', 'Model Files (*.pt)')
        if not file_path:
            return
        try:
            self.detector.load_model(model_path=file_path)
            QMessageBox.information(self, 'Готово', 'Модель загружена')
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка', f'Не удалось загрузить модель:\n{e}')

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Выберите папку с медиа')
        if not folder:
            return
        self.current_folder = folder
        self.folder_btn.setText('Изменить папку')
        self._load_folder_contents(folder)

    def _load_folder_contents(self, folder_path: str):
        # clear existing thumbnails
        for i in reversed(range(self.thumb_layout.count())):
            w = self.thumb_layout.itemAt(i).widget()
            if w:
                w.setParent(None)
        images_ext = ('.png', '.jpg', '.jpeg', '.bmp')
        videos_ext = ('.mp4', '.avi', '.mov', '.mkv')
        try:
            files = sorted(os.listdir(folder_path))
        except Exception:
            files = []

        imgs = []
        vids = []
        for fname in files:
            lower = fname.lower()
            full = os.path.join(folder_path, fname)
            if lower.endswith(images_ext):
                imgs.append((fname, full))
            elif lower.endswith(videos_ext):
                vids.append((fname, full))

        # rebuild media_list
        self.media_list = []

        def make_thumb_widget(name, full, kind):
            w = QWidget()
            w.setObjectName('thumbWidget')
            lay = QVBoxLayout()
            lay.setContentsMargins(4, 4, 4, 4)
            lay.setSpacing(6)
            img_lbl = QLabel()
            img_lbl.setObjectName('thumbImage')
            img_lbl.setFixedSize(220, 140)
            pix = None
            try:
                if kind == 'image':
                    img = cv2.imread(full)
                    if img is not None:
                        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        h, w0 = rgb.shape[:2]
                        qimg = QImage(rgb.data, w0, h, 3 * w0, QImage.Format.Format_RGB888)
                        pix = QPixmap.fromImage(qimg).scaled(img_lbl.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
                else:
                    cap = cv2.VideoCapture(full)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        h, w0 = rgb.shape[:2]
                        qimg = QImage(rgb.data, w0, h, 3 * w0, QImage.Format.Format_RGB888)
                        pix = QPixmap.fromImage(qimg).scaled(img_lbl.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
                    cap.release()
            except Exception:
                pix = None

            if pix is not None:
                rp = self._rounded_pixmap(pix, 12)
                img_lbl.setPixmap(rp)
            else:
                img_lbl.setStyleSheet('background: rgba(255,255,255,0.02); border-radius: 12px;')

            title = QLabel(name)
            title.setObjectName('thumbTitle')
            title.setFixedHeight(20)
            title.setWordWrap(False)
            fm = QFontMetrics(title.font())
            elided = fm.elidedText(name, Qt.TextElideMode.ElideRight, 200)
            title.setText(elided)
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)

            lay.addWidget(img_lbl, alignment=Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(title)
            w.setLayout(lay)
            # clickable area
            w.mousePressEvent = lambda ev, p=full, k=kind: self.show_media_by_path(p, k)
            return w

        # add image widgets
        for fname, full in imgs:
            idx = len(self.media_list)
            self.media_list.append((full, 'image'))
            tw = make_thumb_widget(os.path.basename(fname), full, 'image')
            self.thumb_layout.addWidget(tw)

        # separator between images and videos (visible label)
        if imgs and vids:
            sep_lbl = QLabel('Видео')
            sep_lbl.setStyleSheet('color: #bfbfbf; padding: 8px 6px;')
            sep_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft)
            self.thumb_layout.addWidget(sep_lbl)

        for fname, full in vids:
            idx = len(self.media_list)
            self.media_list.append((full, 'video'))
            tw = make_thumb_widget(os.path.basename(fname), full, 'video')
            self.thumb_layout.addWidget(tw)

        # ensure thumbnails expand vertically so scroll shows all
        self.thumb_layout.addStretch()

        self.update_logo_visibility()

    def _rounded_pixmap(self, pixmap: QPixmap, radius: int) -> QPixmap:
        try:
            size = pixmap.size()
            rounded = QPixmap(size)
            rounded.fill(Qt.GlobalColor.transparent)
            painter = QPainter(rounded)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            path = QPainterPath()
            path.addRoundedRect(0.0, 0.0, float(size.width()), float(size.height()), float(radius), float(radius))
            painter.setClipPath(path)
            painter.drawPixmap(0, 0, pixmap)
            painter.end()
            return rounded
        except Exception:
            return pixmap

    def show_media_by_path(self, path: str, kind: str):
        # try to find index and show, otherwise load directly
        try:
            for i, (p, k) in enumerate(self.media_list):
                if p == path:
                    self.show_media_at_index(i)
                    return
        except Exception:
            pass
        # fallback
        if kind == 'image':
            img = cv2.imread(path)
            if img is not None:
                annotated = self.detector.process_frame(img)
                self._show_frame(annotated)
        else:
            self.start_video_source(path)

    def _on_thumbnail_clicked(self, path: str, kind: str):
        # stop any playing video
        if self.video_thread is not None:
            self.stop_processing()
            self.start_live_btn.setText('Запустить live')
        if kind == 'image':
            img = cv2.imread(path)
            if img is None:
                QMessageBox.critical(self, 'Ошибка', 'Не удалось открыть изображение')
                return
            annotated = self.detector.process_frame(img)
            self._show_frame(annotated)
        else:
            # play video in preview
            self.start_video_source(path)

    def update_logo_visibility(self):
        # show logo when no frame and no active video
        has_frame = self.current_frame is not None
        is_running = self.video_thread is not None
        if not has_frame and not is_running:
            try:
                self.logo_label.setVisible(True)
            except Exception:
                pass
        else:
            try:
                self.logo_label.setVisible(False)
            except Exception:
                pass

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Открыть изображение', '', 'Images (*.png *.jpg *.jpeg *.bmp)')
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.critical(self, 'Ошибка', 'Не удалось открыть изображение')
            return
        annotated = self.detector.process_frame(img)
        self._show_frame(annotated)
        self.update_logo_visibility()

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Открыть видео', '', 'Video Files (*.mp4 *.avi *.mov *.mkv)')
        if not path:
            return
        self.start_video_source(path)

    def toggle_live(self):
        # toggles live on/off; button swaps text
        if self.video_thread is not None:
            # stop live
            self.stop_processing()
            return
        # start live
        self.start_video_source(0)

    def start_video_source(self, source):
        self.stop_processing()
        self.video_thread = VideoThread(self.detector, source=source)
        self.video_thread.frame_updated.connect(self._show_frame)
        # connect position and duration signals for progress control
        try:
            self.video_thread.position_changed.connect(self._on_position_changed)
            self.video_thread.duration_known.connect(self._on_duration_known)
        except Exception:
            pass
        self.video_thread.start()
        # show/hide controls depending on source type
        try:
            is_file_source = isinstance(source, str)
            self.video_controls.setVisible(is_file_source)
            # update start/stop live button text centrally
            if not is_file_source:
                # camera/live source
                self.start_live_btn.setText('Остановить live')
            else:
                # file/video source
                self.start_live_btn.setText('Остановить')
        except Exception:
            pass

        # no auto-recording on start; recording is controlled by `save_recording` button

    def stop_processing(self):
        if self.video_thread is not None:
            # stop any active recording first
            try:
                if getattr(self.video_thread, 'recording', False):
                    self.video_thread.stop_recording()
            except Exception:
                pass
            # if we stopped a recording because live stopped, add it to thumbnails if in current folder
            try:
                lp = getattr(self, '_last_recording_path', None)
                if lp and os.path.exists(lp):
                    folder = getattr(self, 'current_folder', None)
                    if folder and os.path.abspath(os.path.dirname(lp)) == os.path.abspath(folder):
                        self._load_folder_contents(folder)
                self._last_recording_path = None
            except Exception:
                pass
            self.video_thread.stop()
            self.video_thread = None
            # ensure recording flag reset
            self.recording = False
            # reset UI buttons
            try:
                self.save_snapshot_btn.setText('Сохранить запись')
            except Exception:
                pass
            try:
                self.start_live_btn.setText('Запустить live')
            except Exception:
                pass
            try:
                self._rec_blink_timer.stop()
                self._rec_time_timer.stop()
                self.rec_dot.setVisible(False)
                self.rec_time_label.setVisible(False)
                self._record_start_ts = None
                self.rec_time_label.setText('00:00')
            except Exception:
                pass

    def save_recording(self):
        # If live/video is running - toggle video recording
        if self.video_thread is not None:
            # start or stop recording
            if not getattr(self.video_thread, 'recording', False):
                # if user selected a folder earlier, save there automatically
                path = None
                folder = getattr(self, 'current_folder', None)
                if folder and os.path.isdir(folder):
                    ts = time.strftime('%Y%m%d_%H%M%S')
                    path = os.path.join(folder, f'recording_{ts}.mp4')
                else:
                    path, _ = QFileDialog.getSaveFileName(self, 'Сохранить запись', 'recording.mp4', 'MP4 Files (*.mp4);;All Files (*)')
                    if not path:
                        return
                # set frame size for writer from current frame
                if self.current_frame is not None:
                    h, w = self.current_frame.shape[:2]
                    self.video_thread._frame_size = (w, h)
                try:
                    self.video_thread.start_recording(path)
                    self.recording = True
                    self.save_snapshot_btn.setText('Остановить запись')
                    # remember last recording path so we can add it to thumbnails after stop
                    try:
                        self._last_recording_path = path
                    except Exception:
                        self._last_recording_path = None
                    try:
                        self.rec_dot.setVisible(True)
                        self.rec_time_label.setVisible(True)
                        self._record_start_ts = time.time()
                        self._rec_blink_timer.start(600)
                        self._rec_time_timer.start(1000)
                    except Exception:
                        pass
                    QMessageBox.information(self, 'Запись', f'Запись начата: {path}')
                except Exception as e:
                    QMessageBox.critical(self, 'Ошибка', f'Не удалось начать запись:\n{e}')
            else:
                # stop recording
                try:
                    self.video_thread.stop_recording()
                except Exception:
                    pass
                self.recording = False
                self.save_snapshot_btn.setText('Сохранить запись')
                try:
                    self._rec_blink_timer.stop()
                    self._rec_time_timer.stop()
                    self.rec_dot.setVisible(False)
                    self.rec_time_label.setVisible(False)
                    self._record_start_ts = None
                    self.rec_time_label.setText('00:00')
                except Exception:
                    pass
                QMessageBox.information(self, 'Запись', 'Запись остановлена')
                # if last recording was saved into current folder, reload thumbnails
                try:
                    lp = getattr(self, '_last_recording_path', None)
                    if lp and os.path.exists(lp):
                        folder = getattr(self, 'current_folder', None)
                        if folder and os.path.abspath(os.path.dirname(lp)) == os.path.abspath(folder):
                            # reload folder contents to include new recording
                            self._load_folder_contents(folder)
                    # clear last path after handling
                    self._last_recording_path = None
                except Exception:
                    pass
            return

        # Otherwise, save current frame as image
        if self.current_frame is None:
            QMessageBox.information(self, 'Нет изображения', 'Нет текущего кадра для сохранения')
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Сохранить изображение', 'snapshot.png', 'PNG Files (*.png);;JPEG Files (*.jpg *.jpeg)')
        if path:
            try:
                if not cv2.imwrite(path, self.current_frame):
                    raise OSError('OpenCV не записал файл. Проверьте путь и права доступа.')
                QMessageBox.information(self, 'Сохранено', f'Изображение сохранено в {path}')
            except Exception as e:
                QMessageBox.critical(self, 'Ошибка', f'Не удалось сохранить изображение:\n{e}')

    def _on_blink(self):
        try:
            # toggle visibility to create blinking effect
            self.rec_dot.setVisible(not self.rec_dot.isVisible())
        except Exception:
            pass

    def _update_rec_time(self):
        try:
            if self._record_start_ts is None:
                return
            elapsed = int(time.time() - self._record_start_ts)
            mins = elapsed // 60
            secs = elapsed % 60
            self.rec_time_label.setText(f'{mins:02d}:{secs:02d}')
        except Exception:
            pass

    # removed overlay toggle - annotations всегда включены

    def _show_frame(self, frame: np.ndarray):
        # frame expected BGR numpy
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # store current frame (BGR) for saving
        try:
            self.current_frame = frame.copy()
            # update thread frame size if available
            if self.video_thread is not None and getattr(self.video_thread, '_frame_size', None) is None:
                h, w = frame.shape[:2]
                self.video_thread._frame_size = (w, h)
        except Exception:
            pass
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        # scale to label but ensure it never exceeds label bounds
        pix = QPixmap.fromImage(qimg).scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(pix)
        # hide logo when we have content
        self.update_logo_visibility()

    # --- media navigation and controls ---
    def show_media_at_index(self, index: int):
        if index < 0 or index >= len(self.media_list):
            return
        self.current_index = index
        path, kind = self.media_list[index]
        # stop any playing video
        if self.video_thread is not None:
            self.stop_processing()
            self.start_live_btn.setText('Запустить live')
        if kind == 'image':
            img = cv2.imread(path)
            if img is None:
                QMessageBox.critical(self, 'Ошибка', 'Не удалось открыть изображение')
                return
            annotated = self.detector.process_frame(img)
            self._show_frame(annotated)
            self.video_controls.setVisible(False)
            self.progress_slider.setEnabled(False)
        else:
            self.start_video_source(path)
            self.video_controls.setVisible(True)

    def previous_media(self):
        if not self.media_list:
            return
        idx = (self.current_index - 1) if self.current_index > 0 else 0
        self.show_media_at_index(idx)

    def next_media(self):
        if not self.media_list:
            return
        idx = (self.current_index + 1) if (self.current_index + 1) < len(self.media_list) else len(self.media_list) - 1
        self.show_media_at_index(idx)

    def _play_pause_clicked(self):
        if self.video_thread is None:
            return
        if getattr(self.video_thread, '_paused', False):
            self.video_thread.resume()
            self.play_btn.setText('Pause')
        else:
            self.video_thread.pause()
            self.play_btn.setText('Play')

    def _stop_clicked(self):
        if self.video_thread is not None:
            self.stop_processing()
            self.play_btn.setText('Play')

    def _seek_by(self, ms: int):
        try:
            if self.video_thread is not None:
                # get current pos
                pos = 0
                try:
                    pos = int(self.video_thread.cap.get(cv2.CAP_PROP_POS_MSEC))
                except Exception:
                    pass
                target = max(0, pos + ms)
                self.video_thread.set_position(target)
        except Exception:
            pass

    def _on_progress_released(self):
        if self.video_thread is None:
            return
        try:
            val = int(self.progress_slider.value())
            self.video_thread.set_position(val)
        except Exception:
            pass

    def _on_position_changed(self, ms: int):
        try:
            # update slider without emitting signals
            self.progress_slider.blockSignals(True)
            self.progress_slider.setValue(ms)
            self.progress_slider.blockSignals(False)
        except Exception:
            pass

    def _on_duration_known(self, ms: int):
        try:
            self.progress_slider.setRange(0, max(1, ms))
            self.progress_slider.setEnabled(True)
        except Exception:
            pass


def demo_frame():
    """Generated BGR sample for preview; not the output of a trained model."""
    frame = np.full((300, 480, 3), (38, 31, 26), dtype=np.uint8)
    cv2.rectangle(frame, (50, 80), (175, 205), (205, 132, 59), -1)
    cv2.circle(frame, (315, 142), 66, (72, 152, 238), -1)
    return frame


def main():
    demo = '--demo' in sys.argv[1:]
    app = QApplication([arg for arg in sys.argv if arg != '--demo'])
    win = MainWindow()
    win.show()
    if demo:
        win._show_frame(demo_frame())
    sys.exit(app.exec())


if __name__ == '__main__':
    main()


