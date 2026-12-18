import sys
import os
import threading
from pathlib import Path
import subprocess
from multiprocessing import Pool, cpu_count
from scenedetect import detect, ContentDetector
from loguru import logger

# Определяем пути к локальным исполняемым файлам FFmpeg
SCRIPT_DIR = Path(__file__).parent.absolute()
FFMPEG_PATH = SCRIPT_DIR / "ffmpeg.exe"
FFPROBE_PATH = SCRIPT_DIR / "ffprobe.exe"
FFPLAY_PATH = SCRIPT_DIR / "ffplay.exe"

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QGridLayout, QLabel, QPushButton, 
                             QLineEdit, QSpinBox, QDoubleSpinBox, QListWidget, 
                             QListWidgetItem, QProgressBar, QTextEdit, QGroupBox,
                             QFileDialog, QMessageBox, QSplitter, QFrame,
                             QCheckBox, QSlider, QTabWidget, QScrollArea)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QMimeData
from PyQt5.QtGui import QFont, QIcon, QPalette, QColor, QDragEnterEvent, QDropEvent

# Настройка логгера
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    level="INFO"
)
logger.add(
    "video_processing.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    level="DEBUG",
    rotation="10 MB",
    retention="7 days"
)

class VideoProcessingThread(QThread):
    progress_updated = pyqtSignal(int, str)
    log_message = pyqtSignal(str)
    finished = pyqtSignal()
    error_occurred = pyqtSignal(str)
    
    def __init__(self, video_files, settings):
        super().__init__()
        self.video_files = video_files
        self.settings = settings
        self.is_running = True
        
    def run(self):
        try:
            for i, video_path in enumerate(self.video_files):
                if not self.is_running:
                    break
                    
                self.progress_updated.emit(i, os.path.basename(video_path))
                self.log_message.emit(f"Начинаем обработку: {os.path.basename(video_path)}")
                
                # Создаем папку для результатов в той же директории
                video_dir = os.path.dirname(video_path)
                video_name = Path(video_path).stem
                output_dir = os.path.join(video_dir, f"{video_name}_clips")
                
                # Обрабатываем видео
                self.process_single_video(video_path, output_dir)
                
                self.log_message.emit(f"Завершена обработка: {os.path.basename(video_path)}")
            
            if self.is_running:
                self.progress_updated.emit(len(self.video_files), "Обработка завершена!")
                self.log_message.emit("Все видео успешно обработаны!")
            
        except Exception as e:
            self.error_occurred.emit(str(e))
            logger.error(f"Processing error: {e}")
        finally:
            self.finished.emit()
    
    def stop(self):
        self.is_running = False
    
    def process_single_video(self, video_path, output_dir):
        """Обработка одного видео файла"""
        try:
            # Создаем папку для результатов
            os.makedirs(output_dir, exist_ok=True)
            
            # Получаем информацию о видео
            orig_width, orig_height = self.get_video_size(video_path)
            total_duration = self.get_video_duration(video_path)
            
            self.log_message.emit(f"  Разрешение: {orig_width}x{orig_height}")
            self.log_message.emit(f"  Длительность: {total_duration:.2f} сек")
            
            # Детекция сцен
            self.log_message.emit(f"  Детекция сцен (порог: {self.settings['threshold']})...")
            scene_list = detect(video_path, ContentDetector(threshold=self.settings['threshold']))
            self.log_message.emit(f"  Найдено сцен: {len(scene_list)}")
            
            # Создание клипов
            scene_ends = [scene[1].get_seconds() for scene in scene_list]
            clips = self.create_clips(scene_ends, total_duration)
            self.log_message.emit(f"  Создано клипов: {len(clips)}")
            
            # Обработка клипов
            tasks = []
            for i, (start, end) in enumerate(clips):
                output_path = os.path.join(output_dir, f'clip_{i+1:03d}.mp4')
                tasks.append((video_path, start, end, output_path, orig_width, orig_height, self.settings['speed']))
            
            # Параллельная обработка
            self.log_message.emit(f"  Обработка клипов ({cpu_count()} процессов)...")
            with Pool(processes=cpu_count()) as pool:
                pool.map(cut_and_transform_clip, tasks)
            
            self.log_message.emit(f"  Результаты сохранены в: {output_dir}")
            
        except Exception as e:
            self.log_message.emit(f"  Ошибка обработки видео: {str(e)}")
            logger.error(f"Error processing {video_path}: {e}")
            raise
    
    def get_video_duration(self, video_path):
        """Получение длительности видео"""
        try:
            cmd = [str(FFPROBE_PATH), '-v', 'error', '-show_entries', 'format=duration',
                   '-of', 'default=noprint_wrappers=1:nokey=1', video_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, cmd, result.stderr)
            
            output = result.stdout.strip()
            if not output:
                raise ValueError("Empty output from ffprobe")
                
            return float(output)
        except subprocess.TimeoutExpired:
            raise Exception(f"Timeout while getting video duration for {video_path}")
        except (subprocess.CalledProcessError, ValueError, FileNotFoundError) as e:
            logger.error(f"Error getting video duration for {video_path}: {e}")
            raise Exception(f"Не удалось получить информацию о видео: {e}")
    
    def get_video_size(self, video_path):
        """Получение размера видео"""
        try:
            cmd = [str(FFPROBE_PATH), '-v', 'error', '-select_streams', 'v:0',
                   '-show_entries', 'stream=width,height', '-of', 'csv=s=x:p=0', video_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, cmd, result.stderr)
            
            output = result.stdout.strip()
            if not output:
                raise ValueError("Empty output from ffprobe")
                
            width, height = map(int, output.split('x'))
            return width, height
        except subprocess.TimeoutExpired:
            raise Exception(f"Timeout while getting video size for {video_path}")
        except (subprocess.CalledProcessError, ValueError, FileNotFoundError) as e:
            logger.error(f"Error getting video size for {video_path}: {e}")
            raise Exception(f"Не удалось получить размер видео: {e}")
    
    def create_clips(self, scene_ends, total_duration):
        """Создание списка клипов на основе сцен"""
        clips = []
        current_pos = 0.0
        
        while current_pos < total_duration:
            target_end = current_pos + self.settings['max_length']
            candidates = [e for e in scene_ends if current_pos + self.settings['min_length'] <= e <= target_end]
            
            if candidates:
                clip_end = max(candidates)
            else:
                next_ends = [e for e in scene_ends if e > current_pos]
                if next_ends:
                    clip_end = min([e for e in next_ends if e > target_end] or [total_duration])
                else:
                    clip_end = total_duration
                
                if clip_end - current_pos < self.settings['min_length'] and clip_end < total_duration:
                    next_next = [e for e in scene_ends if e > clip_end]
                    if next_next:
                        clip_end = min(next_next)
            
            clips.append((current_pos, min(clip_end, total_duration)))
            current_pos = clip_end
        
        return clips

def cut_and_transform_clip(args):
    """Обработка одного клипа"""
    input_video, start_sec, end_sec, output_path, orig_width, orig_height, speed = args
    duration = end_sec - start_sec
    
    target_width = orig_height
    target_height = int(target_width * 16 / 9)
    
    scale_factor = max(target_width / orig_width, target_height / orig_height)
    scaled_width = int(orig_width * scale_factor)
    scaled_height = int(orig_height * scale_factor)
    crop_x = int((scaled_width - target_width) / 2)
    
    fg_size = min(orig_width, orig_height)
    crop_fg_x = int((orig_width - fg_size) / 2)
    overlay_y = int((target_height - fg_size) / 2)
    
    filter_complex = (
        f"[0:v]scale={scaled_width}:{scaled_height},crop={target_width}:{target_height}:{crop_x}:0,"
        f"boxblur=lr=30:lp=1,setpts={1/speed}*PTS[bg];"
        f"[0:v]crop={fg_size}:{fg_size}:{crop_fg_x}:0,setpts={1/speed}*PTS[fg];"
        f"[bg][fg]overlay=0:{overlay_y}"
    )
    
    # Пробуем разные кодеки в зависимости от доступности
    video_codecs = ['h264_amf', 'h264_nvenc', 'libx264']
    video_codec = None
    
    for codec in video_codecs:
        try:
            # Проверяем доступность кодека
            test_cmd = [str(FFMPEG_PATH), '-f', 'lavfi', '-i', 'testsrc=duration=1:size=320x240:rate=1', 
                       '-c:v', codec, '-f', 'null', '-']
            result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                video_codec = codec
                break
        except:
            continue
    
    if not video_codec:
        video_codec = 'libx264'  # Fallback к программному кодированию
    
    cmd = [
        str(FFMPEG_PATH), '-ss', str(start_sec), '-i', input_video, '-t', str(duration),
        '-filter_complex', filter_complex,
        '-c:v', video_codec, '-c:a', 'aac',
        '-filter:a', f'atempo={speed}',
        output_path, '-y'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, cmd, result.stderr)
        logger.success(f"Processed clip: {output_path}")
    except subprocess.TimeoutExpired:
        logger.error(f"Timeout processing clip {output_path}")
        raise Exception(f"Timeout processing clip {output_path}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Error processing clip {output_path}: {e}")
        raise Exception(f"Ошибка обработки клипа: {e}")

class DragDropListWidget(QListWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QListWidget.DropOnly)
        
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()
    
    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()
    
    def dropEvent(self, event: QDropEvent):
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
        
        added_count = 0
        for file_path in files:
            if os.path.isfile(file_path) and Path(file_path).suffix.lower() in video_extensions:
                # Проверяем, не добавлен ли уже этот файл
                if not self.is_file_already_added(file_path):
                    self.add_video_file(file_path)
                    added_count += 1
        
        if added_count > 0:
            # Уведомляем родительский виджет о добавлении файлов
            if hasattr(self.parent(), 'log_message'):
                self.parent().log_message(f"Добавлено {added_count} видео файлов через drag & drop")
        
        event.acceptProposedAction()
    
    def is_file_already_added(self, file_path):
        """Проверяет, добавлен ли уже файл в список"""
        for i in range(self.count()):
            item = self.item(i)
            if item.data(Qt.UserRole) == file_path:
                return True
        return False
    
    def add_video_file(self, file_path):
        """Добавить видео файл в список"""
        filename = os.path.basename(file_path)
        item = QListWidgetItem(filename)
        item.setData(Qt.UserRole, file_path)
        item.setToolTip(file_path)
        self.addItem(item)

class VideoProcessorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.processing_thread = None
        self.init_ui()
        self.setup_style()
        self.check_ffmpeg()
        
    def init_ui(self):
        self.setWindowTitle("Video Cutter & Speed Tool - PyQt Edition")
        self.setGeometry(100, 100, 1200, 800)
        
        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Главный layout
        main_layout = QHBoxLayout(central_widget)
        
        # Создаем сплиттер для разделения на панели
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Левая панель - настройки и список видео
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        
        # Правая панель - лог и прогресс
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)
        
        # Устанавливаем пропорции сплиттера
        splitter.setSizes([600, 600])
        
    def create_left_panel(self):
        """Создание левой панели с настройками и списком видео"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Заголовок
        title_label = QLabel("Video Cutter & Speed Tool")
        title_label.setFont(QFont("Arial", 16, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #2c3e50; margin: 10px;")
        layout.addWidget(title_label)
        
        # Секция выбора видео
        video_group = QGroupBox("Выбор видео файлов")
        video_layout = QVBoxLayout(video_group)
        
        # Кнопки управления
        button_layout = QHBoxLayout()
        
        self.add_files_btn = QPushButton("Добавить файлы")
        self.add_files_btn.clicked.connect(self.add_video_files)
        self.add_files_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        
        self.clear_btn = QPushButton("Очистить список")
        self.clear_btn.clicked.connect(self.clear_video_list)
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        
        button_layout.addWidget(self.add_files_btn)
        button_layout.addWidget(self.clear_btn)
        button_layout.addStretch()
        
        video_layout.addLayout(button_layout)
        
        # Список видео с drag & drop
        self.video_list = DragDropListWidget()
        self.video_list.setMinimumHeight(200)
        self.video_list.setStyleSheet("""
            QListWidget {
                border: 2px dashed #bdc3c7;
                border-radius: 8px;
                background-color: #f8f9fa;
                padding: 10px;
            }
            QListWidget::item {
                padding: 8px;
                border-bottom: 1px solid #ecf0f1;
                border-radius: 4px;
                margin: 2px;
            }
            QListWidget::item:hover {
                background-color: #e8f4f8;
            }
            QListWidget::item:selected {
                background-color: #3498db;
                color: white;
            }
        """)
        video_layout.addWidget(self.video_list)
        
        # Подсказка для drag & drop
        hint_label = QLabel("💡 Перетащите видео файлы сюда или используйте кнопку 'Добавить файлы'")
        hint_label.setStyleSheet("color: #7f8c8d; font-style: italic; padding: 5px;")
        hint_label.setAlignment(Qt.AlignCenter)
        video_layout.addWidget(hint_label)
        
        layout.addWidget(video_group)
        
        # Секция настроек
        settings_group = QGroupBox("Настройки обработки")
        settings_layout = QGridLayout(settings_group)
        
        # Минимальная длина
        settings_layout.addWidget(QLabel("Минимальная длина (сек):"), 0, 0)
        self.min_length_spin = QSpinBox()
        self.min_length_spin.setRange(10, 300)
        self.min_length_spin.setValue(40)
        self.min_length_spin.setSuffix(" сек")
        settings_layout.addWidget(self.min_length_spin, 0, 1)
        
        # Максимальная длина
        settings_layout.addWidget(QLabel("Максимальная длина (сек):"), 1, 0)
        self.max_length_spin = QSpinBox()
        self.max_length_spin.setRange(20, 600)
        self.max_length_spin.setValue(65)
        self.max_length_spin.setSuffix(" сек")
        settings_layout.addWidget(self.max_length_spin, 1, 1)
        
        # Скорость воспроизведения
        settings_layout.addWidget(QLabel("Скорость воспроизведения:"), 2, 0)
        speed_layout = QHBoxLayout()
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.5, 3.0)
        self.speed_spin.setSingleStep(0.1)
        self.speed_spin.setValue(1.1)
        self.speed_spin.setSuffix("x")
        self.speed_spin.setDecimals(1)
        speed_layout.addWidget(self.speed_spin)
        
        # Слайдер для скорости
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(5, 30)  # 0.5x to 3.0x * 10
        self.speed_slider.setValue(11)  # 1.1x
        self.speed_slider.valueChanged.connect(self.on_speed_slider_changed)
        self.speed_spin.valueChanged.connect(self.on_speed_spin_changed)
        speed_layout.addWidget(self.speed_slider)
        
        settings_layout.addLayout(speed_layout, 2, 1)
        
        # Порог детекции сцен
        settings_layout.addWidget(QLabel("Порог детекции сцен:"), 3, 0)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(10.0, 100.0)
        self.threshold_spin.setSingleStep(5.0)
        self.threshold_spin.setValue(30.0)
        self.threshold_spin.setSuffix("%")
        self.threshold_spin.setDecimals(0)
        settings_layout.addWidget(self.threshold_spin, 3, 1)
        
        layout.addWidget(settings_group)
        
        # Кнопка запуска
        self.start_btn = QPushButton("🚀 Начать обработку")
        self.start_btn.clicked.connect(self.start_processing)
        self.start_btn.setMinimumHeight(50)
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                padding: 15px;
                border-radius: 8px;
                font-size: 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #229954;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        layout.addWidget(self.start_btn)
        
        return panel
    
    def create_right_panel(self):
        """Создание правой панели с логом и прогрессом"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Секция прогресса
        progress_group = QGroupBox("Прогресс обработки")
        progress_layout = QVBoxLayout(progress_group)
        
        self.progress_label = QLabel("Готов к обработке")
        self.progress_label.setStyleSheet("font-weight: bold; color: #2c3e50;")
        progress_layout.addWidget(self.progress_label)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #bdc3c7;
                border-radius: 8px;
                text-align: center;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                border-radius: 6px;
            }
        """)
        progress_layout.addWidget(self.progress_bar)
        
        layout.addWidget(progress_group)
        
        # Секция лога
        log_group = QGroupBox("Лог обработки")
        log_layout = QVBoxLayout(log_group)
        
        # Кнопки управления логом
        log_buttons = QHBoxLayout()
        
        self.clear_log_btn = QPushButton("Очистить лог")
        self.clear_log_btn.clicked.connect(self.clear_log)
        self.clear_log_btn.setStyleSheet("""
            QPushButton {
                background-color: #f39c12;
                color: white;
                border: none;
                padding: 6px 12px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #e67e22;
            }
        """)
        
        log_buttons.addWidget(self.clear_log_btn)
        log_buttons.addStretch()
        
        log_layout.addLayout(log_buttons)
        
        # Текстовое поле для лога
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("""
            QTextEdit {
                background-color: #2c3e50;
                color: #ecf0f1;
                border: 1px solid #34495e;
                border-radius: 8px;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 12px;
                padding: 10px;
            }
        """)
        log_layout.addWidget(self.log_text)
        
        layout.addWidget(log_group)
        
        return panel
    
    def setup_style(self):
        """Настройка стилей приложения"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #ecf0f1;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #bdc3c7;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #2c3e50;
            }
            QLabel {
                color: #2c3e50;
            }
            QSpinBox, QDoubleSpinBox {
                padding: 5px;
                border: 2px solid #bdc3c7;
                border-radius: 4px;
                background-color: white;
            }
            QSpinBox:focus, QDoubleSpinBox:focus {
                border-color: #3498db;
            }
            QSlider::groove:horizontal {
                border: 1px solid #bdc3c7;
                height: 8px;
                background: #ecf0f1;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #3498db;
                border: 1px solid #2980b9;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QSlider::handle:horizontal:hover {
                background: #2980b9;
            }
        """)
    
    def check_ffmpeg(self):
        """Проверка наличия локальных исполняемых файлов FFmpeg"""
        try:
            # Проверяем существование файлов
            if not FFMPEG_PATH.exists():
                raise FileNotFoundError(f"FFmpeg не найден: {FFMPEG_PATH}")
            
            if not FFPROBE_PATH.exists():
                raise FileNotFoundError(f"FFprobe не найден: {FFPROBE_PATH}")
            
            # Проверяем работоспособность ffmpeg
            result = subprocess.run([str(FFMPEG_PATH), '-version'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, [str(FFMPEG_PATH), '-version'])
            
            # Проверяем работоспособность ffprobe
            result = subprocess.run([str(FFPROBE_PATH), '-version'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, [str(FFPROBE_PATH), '-version'])
            
            self.log_message("✅ Локальные исполняемые файлы FFmpeg найдены и работают")
            self.log_message(f"   FFmpeg: {FFMPEG_PATH}")
            self.log_message(f"   FFprobe: {FFPROBE_PATH}")
            
        except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            error_msg = f"""
❌ ОШИБКА: Локальные исполняемые файлы FFmpeg не найдены или не работают!

Ожидаемые файлы:
- {FFMPEG_PATH}
- {FFPROBE_PATH}
- {FFPLAY_PATH}

Для работы программы:
1. Скачайте FFmpeg с https://ffmpeg.org/download.html
2. Распакуйте архив
3. Скопируйте ffmpeg.exe, ffprobe.exe и ffplay.exe в папку с программой

Или используйте скрипт install_ffmpeg.py для автоматической установки.

Ошибка: {str(e)}
            """
            self.log_message(error_msg)
            QMessageBox.critical(self, "FFmpeg не найден", 
                               f"Локальные исполняемые файлы FFmpeg не найдены в папке программы.\n\n"
                               f"Ожидаемые файлы:\n"
                               f"- {FFMPEG_PATH}\n"
                               f"- {FFPROBE_PATH}\n"
                               f"- {FFPLAY_PATH}\n\n"
                               f"Пожалуйста, скопируйте эти файлы в папку с программой.")
    
    def on_speed_slider_changed(self, value):
        """Обработка изменения слайдера скорости"""
        speed = value / 10.0
        self.speed_spin.setValue(speed)
    
    def on_speed_spin_changed(self, value):
        """Обработка изменения спинбокса скорости"""
        slider_value = int(value * 10)
        self.speed_slider.setValue(slider_value)
    
    def add_video_files(self):
        """Добавление видео файлов через диалог"""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите видео файлы",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.m4v);;All Files (*)"
        )
        
        for file_path in files:
            self.video_list.add_video_file(file_path)
        
        if files:
            self.log_message(f"Добавлено {len(files)} видео файлов")
    
    def clear_video_list(self):
        """Очистка списка видео"""
        self.video_list.clear()
        self.log_message("Список видео очищен")
    
    def clear_log(self):
        """Очистка лога"""
        self.log_text.clear()
    
    def log_message(self, message):
        """Добавление сообщения в лог"""
        self.log_text.append(f"[{QTimer().remainingTime()}] {message}")
        self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())
    
    def start_processing(self):
        """Запуск обработки видео"""
        if self.video_list.count() == 0:
            QMessageBox.warning(self, "Предупреждение", "Добавьте видео файлы для обработки")
            return
        
        # Получаем список файлов
        video_files = []
        for i in range(self.video_list.count()):
            item = self.video_list.item(i)
            video_files.append(item.data(Qt.UserRole))
        
        # Получаем настройки
        settings = {
            'min_length': self.min_length_spin.value(),
            'max_length': self.max_length_spin.value(),
            'speed': self.speed_spin.value(),
            'threshold': self.threshold_spin.value()
        }
        
        # Блокируем кнопку запуска
        self.start_btn.setEnabled(False)
        self.start_btn.setText("⏳ Обработка...")
        
        # Настраиваем прогресс-бар
        self.progress_bar.setMaximum(len(video_files))
        self.progress_bar.setValue(0)
        
        # Запускаем поток обработки
        self.processing_thread = VideoProcessingThread(video_files, settings)
        self.processing_thread.progress_updated.connect(self.update_progress)
        self.processing_thread.log_message.connect(self.log_message)
        self.processing_thread.finished.connect(self.processing_finished)
        self.processing_thread.error_occurred.connect(self.processing_error)
        self.processing_thread.start()
    
    def update_progress(self, current, message):
        """Обновление прогресса"""
        self.progress_bar.setValue(current)
        self.progress_label.setText(f"Обработка: {message}")
    
    def processing_finished(self):
        """Завершение обработки"""
        self.start_btn.setEnabled(True)
        self.start_btn.setText("🚀 Начать обработку")
        self.progress_label.setText("Обработка завершена!")
        QMessageBox.information(self, "Успех", "Все видео успешно обработаны!")
    
    def processing_error(self, error_message):
        """Обработка ошибки"""
        self.start_btn.setEnabled(True)
        self.start_btn.setText("🚀 Начать обработку")
        self.progress_label.setText("Ошибка обработки")
        QMessageBox.critical(self, "Ошибка", f"Произошла ошибка: {error_message}")
    
    def closeEvent(self, event):
        """Обработка закрытия приложения"""
        if self.processing_thread and self.processing_thread.isRunning():
            reply = QMessageBox.question(
                self, 
                "Подтверждение", 
                "Обработка еще выполняется. Вы уверены, что хотите закрыть приложение?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.processing_thread.stop()
                self.processing_thread.wait()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Video Cutter & Speed Tool")
    app.setApplicationVersion("2.0")
    
    # Устанавливаем иконку приложения (если есть)
    # app.setWindowIcon(QIcon("icon.png"))
    
    window = VideoProcessorGUI()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
