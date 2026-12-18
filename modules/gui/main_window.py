"""
Главное окно приложения с поддержкой всех модулей.
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Optional
from loguru import logger

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QGridLayout, QLabel, QPushButton, QLineEdit, QSpinBox, QDoubleSpinBox, 
    QListWidget, QListWidgetItem, QProgressBar, QTextEdit, QGroupBox,
    QFileDialog, QMessageBox, QSplitter, QFrame, QCheckBox, QSlider, 
    QTabWidget, QScrollArea, QComboBox, QFormLayout
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QMimeData
from PyQt5.QtGui import QFont, QIcon, QPalette, QColor, QDragEnterEvent, QDropEvent

# Импорты модулей
from ..core import VideoProcessor, Config
from ..core.config import TranscriptionConfig, AudioAnalysisConfig, SegmentationConfig, ProcessingConfig, PostProcessingConfig


class VideoProcessingThread(QThread):
    """Поток для обработки видео."""
    
    progress_updated = pyqtSignal(int, str)
    log_message = pyqtSignal(str)
    finished = pyqtSignal()
    error_occurred = pyqtSignal(str)
    
    def __init__(self, video_files: List[str], config: Config):
        super().__init__()
        self.video_files = video_files
        self.config = config
        self.is_running = True
        self.processor = None
        
    def run(self):
        """Выполнение обработки видео."""
        try:
            # Инициализируем процессор
            self.processor = VideoProcessor(self.config)
            self.processor.initialize_modules()
            
            for i, video_path in enumerate(self.video_files):
                if not self.is_running:
                    break
                    
                self.progress_updated.emit(i, os.path.basename(video_path))
                self.log_message.emit(f"Начинаем обработку: {os.path.basename(video_path)}")
                
                # Создаем папку для результатов
                video_dir = os.path.dirname(video_path)
                video_name = Path(video_path).stem
                output_dir = os.path.join(video_dir, f"{video_name}_smart_clips")
                
                # Обрабатываем видео
                results = self.processor.process_video(video_path, output_dir)
                
                if results["success"]:
                    stats = self.processor.get_processing_stats(results)
                    self.log_message.emit(f"Завершена обработка: {os.path.basename(video_path)}")
                    self.log_message.emit(f"  Создано сегментов: {stats['created_segments']}")
                    self.log_message.emit(f"  Сегментов транскрипции: {stats['transcription_segments']}")
                    if self.config.postprocessing.output_format != "16:9":
                        self.log_message.emit(f"  Формат: {self.config.postprocessing.output_format}")
                else:
                    self.log_message.emit(f"Ошибка обработки: {results.get('error', 'Неизвестная ошибка')}")
            
            if self.is_running:
                self.progress_updated.emit(len(self.video_files), "Обработка завершена!")
                self.log_message.emit("Все видео успешно обработаны!")
            
        except Exception as e:
            self.error_occurred.emit(str(e))
            logger.error(f"Processing error: {e}")
        finally:
            if self.processor:
                self.processor.cleanup()
            self.finished.emit()
    
    def stop(self):
        """Остановка обработки."""
        self.is_running = False


class DragDropListWidget(QListWidget):
    """Виджет списка с поддержкой drag & drop."""
    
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
                if not self.is_file_already_added(file_path):
                    self.add_video_file(file_path)
                    added_count += 1
        
        if added_count > 0:
            if hasattr(self.parent(), 'log_message'):
                self.parent().log_message(f"Добавлено {added_count} видео файлов через drag & drop")
        
        event.acceptProposedAction()
    
    def is_file_already_added(self, file_path):
        """Проверка, добавлен ли уже файл."""
        for i in range(self.count()):
            item = self.item(i)
            if item.data(Qt.UserRole) == file_path:
                return True
        return False
    
    def add_video_file(self, file_path):
        """Добавление видео файла в список."""
        filename = os.path.basename(file_path)
        item = QListWidgetItem(filename)
        item.setData(Qt.UserRole, file_path)
        item.setToolTip(file_path)
        self.addItem(item)


class MainWindow(QMainWindow):
    """Главное окно приложения."""
    
    def __init__(self):
        super().__init__()
        self.processing_thread = None
        self.config = Config()
        
        self.init_ui()
        self.setup_style()
        self.load_config_to_ui()
        
    def init_ui(self):
        """Инициализация интерфейса."""
        self.setWindowTitle("Smart Video Cutter - Умная нарезка видео")
        self.setGeometry(100, 100, 1400, 900)
        
        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Главный layout
        main_layout = QHBoxLayout(central_widget)
        
        # Создаем сплиттер
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Левая панель - настройки
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        
        # Правая панель - лог и прогресс
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)
        
        # Устанавливаем пропорции
        splitter.setSizes([700, 700])
        
    def create_left_panel(self):
        """Создание левой панели с настройками."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Заголовок
        title_label = QLabel("Smart Video Cutter")
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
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
        self.add_files_btn.setStyleSheet(self.get_button_style("#3498db"))
        
        self.clear_btn = QPushButton("Очистить список")
        self.clear_btn.clicked.connect(self.clear_video_list)
        self.clear_btn.setStyleSheet(self.get_button_style("#e74c3c"))
        
        button_layout.addWidget(self.add_files_btn)
        button_layout.addWidget(self.clear_btn)
        button_layout.addStretch()
        
        video_layout.addLayout(button_layout)
        
        # Список видео
        self.video_list = DragDropListWidget()
        self.video_list.setMinimumHeight(150)
        self.video_list.setStyleSheet(self.get_list_style())
        video_layout.addWidget(self.video_list)
        
        # Подсказка
        hint_label = QLabel("💡 Перетащите видео файлы сюда или используйте кнопку 'Добавить файлы'")
        hint_label.setStyleSheet("color: #7f8c8d; font-style: italic; padding: 5px;")
        hint_label.setAlignment(Qt.AlignCenter)
        video_layout.addWidget(hint_label)
        
        layout.addWidget(video_group)
        
        # Создаем табы для настроек
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #bdc3c7;
                border-radius: 8px;
                background-color: white;
            }
            QTabBar::tab {
                background-color: #ecf0f1;
                padding: 8px 16px;
                margin-right: 2px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
            }
            QTabBar::tab:selected {
                background-color: white;
                border-bottom: 2px solid #3498db;
            }
        """)
        
        # Таб общих настроек
        self.create_processing_tab()
        
        # Таб настроек транскрибации
        self.create_transcription_tab()
        
        # Таб настроек анализа аудио
        self.create_audio_analysis_tab()
        
        # Таб настроек сегментации
        self.create_segmentation_tab()
        
        # Таб настроек постобработки
        self.create_postprocessing_tab()
        
        layout.addWidget(self.settings_tabs)
        
        # Кнопки управления
        control_layout = QHBoxLayout()
        
        self.save_config_btn = QPushButton("💾 Сохранить настройки")
        self.save_config_btn.clicked.connect(self.save_config)
        self.save_config_btn.setStyleSheet(self.get_button_style("#f39c12"))
        
        self.start_btn = QPushButton("🚀 Начать обработку")
        self.start_btn.clicked.connect(self.start_processing)
        self.start_btn.setMinimumHeight(50)
        self.start_btn.setStyleSheet(self.get_button_style("#27ae60", font_size="16px"))
        
        control_layout.addWidget(self.save_config_btn)
        control_layout.addWidget(self.start_btn)
        
        layout.addLayout(control_layout)
        
        return panel
    
    def create_processing_tab(self):
        """Создание таба общих настроек обработки."""
        tab = QWidget()
        layout = QFormLayout(tab)
        
        # Индикатор режима
        self.mode_label = QLabel("Режим: Полный")
        self.mode_label.setStyleSheet("font-weight: bold; color: #27ae60;")
        layout.addRow("Режим работы:", self.mode_label)
        
        # Включение/выключение модулей
        self.enable_transcription_cb = QCheckBox("Включить транскрибацию")
        self.enable_transcription_cb.setChecked(True)
        layout.addRow("Транскрибация:", self.enable_transcription_cb)
        
        self.enable_audio_analysis_cb = QCheckBox("Включить анализ аудио")
        self.enable_audio_analysis_cb.setChecked(True)
        layout.addRow("Анализ аудио:", self.enable_audio_analysis_cb)
        
        self.enable_smart_segmentation_cb = QCheckBox("Включить умную сегментацию")
        self.enable_smart_segmentation_cb.setChecked(True)
        layout.addRow("Умная сегментация:", self.enable_smart_segmentation_cb)
        
        self.enable_scene_detection_cb = QCheckBox("Включить детекцию сцен")
        self.enable_scene_detection_cb.setChecked(True)
        layout.addRow("Детекция сцен:", self.enable_scene_detection_cb)
        
        # Порог детекции сцен
        self.scene_threshold_spin = QDoubleSpinBox()
        self.scene_threshold_spin.setRange(10.0, 100.0)
        self.scene_threshold_spin.setValue(30.0)
        self.scene_threshold_spin.setSuffix("%")
        self.scene_threshold_spin.setDecimals(0)
        layout.addRow("Порог детекции сцен:", self.scene_threshold_spin)
        
        # Кнопка проверки зависимостей
        self.check_deps_btn = QPushButton("🔍 Проверить зависимости")
        self.check_deps_btn.clicked.connect(self.check_dependencies)
        self.check_deps_btn.setStyleSheet(self.get_button_style("#3498db"))
        layout.addRow("Проверка:", self.check_deps_btn)
        
        self.settings_tabs.addTab(tab, "Общие")
    
    def create_transcription_tab(self):
        """Создание таба настроек транскрибации."""
        tab = QWidget()
        layout = QFormLayout(tab)
        
        # Модель Whisper
        self.whisper_model_combo = QComboBox()
        self.whisper_model_combo.addItems(["tiny", "base", "small", "medium", "large"])
        self.whisper_model_combo.setCurrentText("base")
        layout.addRow("Модель Whisper:", self.whisper_model_combo)
        
        # Язык
        self.language_combo = QComboBox()
        self.language_combo.addItems([
            "auto", "ru", "en", "es", "fr", "de", "it", "pt", "ja", "ko", "zh"
        ])
        self.language_combo.setCurrentText("ru")
        layout.addRow("Язык:", self.language_combo)
        
        # Таймкоды слов
        self.word_timestamps_cb = QCheckBox("Включить таймкоды слов")
        self.word_timestamps_cb.setChecked(True)
        layout.addRow("Таймкоды слов:", self.word_timestamps_cb)
        
        self.settings_tabs.addTab(tab, "Транскрибация")
    
    def create_audio_analysis_tab(self):
        """Создание таба настроек анализа аудио."""
        tab = QWidget()
        layout = QFormLayout(tab)
        
        # Частота дискретизации
        self.sample_rate_spin = QSpinBox()
        self.sample_rate_spin.setRange(8000, 48000)
        self.sample_rate_spin.setValue(22050)
        self.sample_rate_spin.setSuffix(" Hz")
        layout.addRow("Частота дискретизации:", self.sample_rate_spin)
        
        # Размер шага
        self.hop_length_spin = QSpinBox()
        self.hop_length_spin.setRange(256, 2048)
        self.hop_length_spin.setValue(512)
        layout.addRow("Размер шага:", self.hop_length_spin)
        
        # Порог тишины
        self.silence_threshold_spin = QDoubleSpinBox()
        self.silence_threshold_spin.setRange(0.001, 0.1)
        self.silence_threshold_spin.setValue(0.01)
        self.silence_threshold_spin.setDecimals(3)
        layout.addRow("Порог тишины:", self.silence_threshold_spin)
        
        self.settings_tabs.addTab(tab, "Анализ аудио")
    
    def create_segmentation_tab(self):
        """Создание таба настроек сегментации."""
        tab = QWidget()
        layout = QFormLayout(tab)
        
        # Минимальная длина
        self.min_length_spin = QDoubleSpinBox()
        self.min_length_spin.setRange(10.0, 300.0)
        self.min_length_spin.setValue(30.0)
        self.min_length_spin.setSuffix(" сек")
        self.min_length_spin.setDecimals(1)
        layout.addRow("Минимальная длина:", self.min_length_spin)
        
        # Максимальная длина
        self.max_length_spin = QDoubleSpinBox()
        self.max_length_spin.setRange(20.0, 600.0)
        self.max_length_spin.setValue(120.0)
        self.max_length_spin.setSuffix(" сек")
        self.max_length_spin.setDecimals(1)
        layout.addRow("Максимальная длина:", self.max_length_spin)
        
        # Порог интереса
        self.interest_threshold_spin = QDoubleSpinBox()
        self.interest_threshold_spin.setRange(0.1, 1.0)
        self.interest_threshold_spin.setValue(0.6)
        self.interest_threshold_spin.setDecimals(1)
        layout.addRow("Порог интереса:", self.interest_threshold_spin)
        
        # Порог перекрытия
        self.overlap_threshold_spin = QDoubleSpinBox()
        self.overlap_threshold_spin.setRange(0.0, 30.0)
        self.overlap_threshold_spin.setValue(10.0)
        self.overlap_threshold_spin.setSuffix(" сек")
        self.overlap_threshold_spin.setDecimals(1)
        layout.addRow("Порог перекрытия:", self.overlap_threshold_spin)
        
        # Скорость воспроизведения
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.5, 3.0)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setSuffix("x")
        self.speed_spin.setDecimals(1)
        layout.addRow("Скорость воспроизведения:", self.speed_spin)
        
        self.settings_tabs.addTab(tab, "Сегментация")
    
    def create_postprocessing_tab(self):
        """Создание оптимизированной вкладки настроек постобработки."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Основные настройки в компактном виде
        main_group = QGroupBox("Основные настройки")
        main_layout = QFormLayout(main_group)
        
        # Формат выходного видео
        self.output_format_combo = QComboBox()
        self.output_format_combo.addItems(["9:16 (вертикальное)", "16:9 (горизонтальное)", "1:1 (квадратное)"])
        self.output_format_combo.setCurrentText("9:16 (вертикальное)")
        main_layout.addRow("Формат видео:", self.output_format_combo)
        
        layout.addWidget(main_group)
        
        # Настройки фона
        background_group = QGroupBox("Настройки фона")
        background_layout = QVBoxLayout(background_group)
        
        # Использовать фон
        self.use_background_cb = QCheckBox("Использовать фоновое видео/изображение")
        self.use_background_cb.setChecked(True)
        self.use_background_cb.toggled.connect(self.toggle_background_options)
        background_layout.addWidget(self.use_background_cb)
        
        # Тип фона
        background_type_layout = QHBoxLayout()
        background_type_layout.addWidget(QLabel("Тип фона:"))
        
        self.background_type_combo = QComboBox()
        self.background_type_combo.addItems(["Оригинальное видео (размытое)", "Пользовательское видео", "Пользовательское изображение"])
        self.background_type_combo.currentTextChanged.connect(self.on_background_type_changed)
        background_type_layout.addWidget(self.background_type_combo)
        background_layout.addLayout(background_type_layout)
        
        # Выбор пользовательского фона
        self.background_file_layout = QHBoxLayout()
        self.background_path_label = QLabel("Файл не выбран")
        self.background_path_label.setStyleSheet("color: #7f8c8d; font-style: italic;")
        
        self.select_background_btn = QPushButton("Выбрать файл")
        self.select_background_btn.clicked.connect(self.select_background_file)
        self.select_background_btn.setStyleSheet(self.get_button_style("#3498db"))
        
        self.background_file_layout.addWidget(self.background_path_label)
        self.background_file_layout.addWidget(self.select_background_btn)
        background_layout.addLayout(self.background_file_layout)
        
        # Ползунок размытия
        blur_layout = QVBoxLayout()
        blur_label_layout = QHBoxLayout()
        blur_label_layout.addWidget(QLabel("Размытие фона:"))
        self.blur_value_label = QLabel("30")
        self.blur_value_label.setStyleSheet("font-weight: bold; color: #2c3e50;")
        blur_label_layout.addWidget(self.blur_value_label)
        blur_label_layout.addStretch()
        blur_layout.addLayout(blur_label_layout)
        
        self.blur_strength_slider = QSlider(Qt.Horizontal)
        self.blur_strength_slider.setRange(0, 100)
        self.blur_strength_slider.setValue(30)
        self.blur_strength_slider.setTickPosition(QSlider.TicksBelow)
        self.blur_strength_slider.setTickInterval(10)
        self.blur_strength_slider.valueChanged.connect(self.update_blur_value)
        blur_layout.addWidget(self.blur_strength_slider)
        
        # Подписи к ползунку
        blur_labels_layout = QHBoxLayout()
        blur_labels_layout.addWidget(QLabel("0"))
        blur_labels_layout.addStretch()
        blur_labels_layout.addWidget(QLabel("50"))
        blur_labels_layout.addStretch()
        blur_labels_layout.addWidget(QLabel("100"))
        blur_layout.addLayout(blur_labels_layout)
        
        background_layout.addLayout(blur_layout)
        layout.addWidget(background_group)
        
        # Настройки качества
        quality_group = QGroupBox("Качество и кодеки")
        quality_layout = QFormLayout(quality_group)
        
        # Качество видео
        self.video_quality_combo = QComboBox()
        self.video_quality_combo.addItems(["Высокое (медленно)", "Среднее (быстро)", "Низкое (очень быстро)"])
        self.video_quality_combo.setCurrentText("Высокое (медленно)")
        quality_layout.addRow("Качество:", self.video_quality_combo)
        
        # Кодек видео
        self.video_codec_combo = QComboBox()
        self.video_codec_combo.addItems(["libx264 (универсальный)", "h264_nvenc (NVIDIA)", "h264_amf (AMD)"])
        self.video_codec_combo.setCurrentText("libx264 (универсальный)")
        quality_layout.addRow("Кодек:", self.video_codec_combo)
        
        layout.addWidget(quality_group)
        
        # Инициализируем состояние элементов
        self.toggle_background_options(True)
        self.on_background_type_changed("Оригинальное видео (размытое)")
        
        # Добавляем растягивающийся элемент для выравнивания
        layout.addStretch()
        
        self.settings_tabs.addTab(tab, "Постобработка")
    
    def create_right_panel(self):
        """Создание правой панели с логом и прогрессом."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Секция прогресса
        progress_group = QGroupBox("Прогресс обработки")
        progress_layout = QVBoxLayout(progress_group)
        
        self.progress_label = QLabel("Готов к обработке")
        self.progress_label.setStyleSheet("font-weight: bold; color: #2c3e50;")
        progress_layout.addWidget(self.progress_label)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet(self.get_progress_style())
        progress_layout.addWidget(self.progress_bar)
        
        layout.addWidget(progress_group)
        
        # Секция лога
        log_group = QGroupBox("Лог обработки")
        log_layout = QVBoxLayout(log_group)
        
        # Кнопки управления логом
        log_buttons = QHBoxLayout()
        
        self.clear_log_btn = QPushButton("Очистить лог")
        self.clear_log_btn.clicked.connect(self.clear_log)
        self.clear_log_btn.setStyleSheet(self.get_button_style("#f39c12"))
        
        log_buttons.addWidget(self.clear_log_btn)
        log_buttons.addStretch()
        
        log_layout.addLayout(log_buttons)
        
        # Текстовое поле для лога
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet(self.get_log_style())
        log_layout.addWidget(self.log_text)
        
        layout.addWidget(log_group)
        
        return panel
    
    def get_button_style(self, color: str, font_size: str = "12px") -> str:
        """Получение стиля для кнопок."""
        return f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
                font-size: {font_size};
            }}
            QPushButton:hover {{
                background-color: {self.darken_color(color)};
            }}
            QPushButton:disabled {{
                background-color: #95a5a6;
            }}
        """
    
    def darken_color(self, color: str) -> str:
        """Затемнение цвета для hover эффекта."""
        color_map = {
            "#3498db": "#2980b9",
            "#e74c3c": "#c0392b",
            "#f39c12": "#e67e22",
            "#27ae60": "#229954"
        }
        return color_map.get(color, color)
    
    def get_list_style(self) -> str:
        """Получение стиля для списка."""
        return """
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
        """
    
    def get_progress_style(self) -> str:
        """Получение стиля для прогресс-бара."""
        return """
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
        """
    
    def get_log_style(self) -> str:
        """Получение стиля для лога."""
        return """
            QTextEdit {
                background-color: #2c3e50;
                color: #ecf0f1;
                border: 1px solid #34495e;
                border-radius: 8px;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 12px;
                padding: 10px;
            }
        """
    
    def setup_style(self):
        """Настройка общих стилей приложения."""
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
            QSpinBox, QDoubleSpinBox, QComboBox {
                padding: 5px;
                border: 2px solid #bdc3c7;
                border-radius: 4px;
                background-color: white;
            }
            QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
                border-color: #3498db;
            }
            QCheckBox {
                color: #2c3e50;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
            }
            QCheckBox::indicator:unchecked {
                border: 2px solid #bdc3c7;
                background-color: white;
                border-radius: 3px;
            }
            QCheckBox::indicator:checked {
                border: 2px solid #3498db;
                background-color: #3498db;
                border-radius: 3px;
            }
        """)
    
    def load_config_to_ui(self):
        """Загрузка конфигурации в интерфейс."""
        try:
            # Обновляем индикатор режима
            if self.config.processing.fallback_mode:
                self.mode_label.setText("Режим: Fallback (только детекция сцен)")
                self.mode_label.setStyleSheet("font-weight: bold; color: #e74c3c;")
            else:
                self.mode_label.setText("Режим: Полный")
                self.mode_label.setStyleSheet("font-weight: bold; color: #27ae60;")
            
            # Общие настройки
            self.enable_transcription_cb.setChecked(self.config.processing.enable_transcription)
            self.enable_audio_analysis_cb.setChecked(self.config.processing.enable_audio_analysis)
            self.enable_smart_segmentation_cb.setChecked(self.config.processing.enable_smart_segmentation)
            self.enable_scene_detection_cb.setChecked(self.config.processing.enable_scene_detection)
            self.scene_threshold_spin.setValue(self.config.processing.scene_threshold)
            
            # Блокируем чекбоксы в fallback режиме
            if self.config.processing.fallback_mode:
                self.enable_transcription_cb.setEnabled(False)
                self.enable_audio_analysis_cb.setEnabled(False)
                self.enable_smart_segmentation_cb.setEnabled(False)
            
            # Настройки транскрибации
            self.whisper_model_combo.setCurrentText(self.config.transcription.model_size)
            self.language_combo.setCurrentText(self.config.transcription.language)
            self.word_timestamps_cb.setChecked(self.config.transcription.word_timestamps)
            
            # Настройки анализа аудио
            self.sample_rate_spin.setValue(self.config.audio_analysis.sample_rate)
            self.hop_length_spin.setValue(self.config.audio_analysis.hop_length)
            self.silence_threshold_spin.setValue(self.config.audio_analysis.silence_threshold)
            
            # Настройки сегментации
            self.min_length_spin.setValue(self.config.segmentation.min_length)
            self.max_length_spin.setValue(self.config.segmentation.max_length)
            self.interest_threshold_spin.setValue(self.config.segmentation.interest_threshold)
            self.overlap_threshold_spin.setValue(self.config.segmentation.overlap_threshold)
            self.speed_spin.setValue(self.config.segmentation.speed)
            
            # Настройки постобработки
            # Формат видео
            format_text = f"{self.config.postprocessing.output_format} (вертикальное)" if self.config.postprocessing.output_format == "9:16" else f"{self.config.postprocessing.output_format} (горизонтальное)" if self.config.postprocessing.output_format == "16:9" else f"{self.config.postprocessing.output_format} (квадратное)"
            self.output_format_combo.setCurrentText(format_text)
            
            self.blur_strength_spin.setValue(self.config.postprocessing.blur_strength)
            
            # Качество видео
            quality_text = f"{self.config.postprocessing.video_quality.capitalize()} (медленно)" if self.config.postprocessing.video_quality == "high" else f"{self.config.postprocessing.video_quality.capitalize()} (быстро)" if self.config.postprocessing.video_quality == "medium" else f"{self.config.postprocessing.video_quality.capitalize()} (очень быстро)"
            self.video_quality_combo.setCurrentText(quality_text)
            
            # Кодек видео
            codec_text = f"{self.config.postprocessing.video_codec} (универсальный)" if self.config.postprocessing.video_codec == "libx264" else f"{self.config.postprocessing.video_codec} (NVIDIA)" if self.config.postprocessing.video_codec == "h264_nvenc" else f"{self.config.postprocessing.video_codec} (AMD)"
            self.video_codec_combo.setCurrentText(codec_text)
            
            self.log_message("Конфигурация загружена в интерфейс")
            
        except Exception as e:
            self.log_message(f"Ошибка загрузки конфигурации: {e}")
    
    def check_dependencies(self):
        """Проверка зависимостей."""
        try:
            from ..core.module_loader import check_ai_dependencies, get_missing_dependencies
            
            self.log_message("Проверка зависимостей...")
            
            # Проверяем ИИ-зависимости
            ai_deps = check_ai_dependencies()
            missing_deps = get_missing_dependencies()
            
            if missing_deps:
                self.log_message(f"⚠️  Отсутствуют зависимости: {', '.join(missing_deps)}")
                self.log_message("🔄 Включен fallback режим")
                
                # Обновляем конфигурацию
                self.config.processing.fallback_mode = True
                self.config.processing.enable_transcription = False
                self.config.processing.enable_audio_analysis = False
                self.config.processing.enable_smart_segmentation = False
                
                # Обновляем интерфейс
                self.load_config_to_ui()
                
                QMessageBox.warning(
                    self, 
                    "Fallback режим", 
                    f"Отсутствуют ИИ-зависимости: {', '.join(missing_deps)}\n\n"
                    "Включен fallback режим (только детекция сцен).\n"
                    "Для полной функциональности установите недостающие пакеты:\n"
                    f"pip install {' '.join(missing_deps)}"
                )
            else:
                self.log_message("✅ Все зависимости доступны")
                QMessageBox.information(
                    self, 
                    "Зависимости", 
                    "Все ИИ-зависимости установлены и доступны!"
                )
                
        except Exception as e:
            self.log_message(f"Ошибка проверки зависимостей: {e}")
            QMessageBox.critical(self, "Ошибка", f"Ошибка проверки зависимостей: {e}")
    
    def save_config(self):
        """Сохранение конфигурации из интерфейса."""
        try:
            # Общие настройки
            self.config.update_config('processing',
                enable_transcription=self.enable_transcription_cb.isChecked(),
                enable_audio_analysis=self.enable_audio_analysis_cb.isChecked(),
                enable_smart_segmentation=self.enable_smart_segmentation_cb.isChecked(),
                enable_scene_detection=self.enable_scene_detection_cb.isChecked(),
                scene_threshold=self.scene_threshold_spin.value()
            )
            
            # Настройки транскрибации
            self.config.update_config('transcription',
                model_size=self.whisper_model_combo.currentText(),
                language=self.language_combo.currentText(),
                word_timestamps=self.word_timestamps_cb.isChecked()
            )
            
            # Настройки анализа аудио
            self.config.update_config('audio_analysis',
                sample_rate=self.sample_rate_spin.value(),
                hop_length=self.hop_length_spin.value(),
                silence_threshold=self.silence_threshold_spin.value()
            )
            
            # Настройки сегментации
            self.config.update_config('segmentation',
                min_length=self.min_length_spin.value(),
                max_length=self.max_length_spin.value(),
                interest_threshold=self.interest_threshold_spin.value(),
                overlap_threshold=self.overlap_threshold_spin.value(),
                speed=self.speed_spin.value()
            )
            
            # Настройки постобработки
            background_type_text = self.background_type_combo.currentText()
            if "видео" in background_type_text and "Пользовательское" in background_type_text:
                background_type = "video"
            elif "изображение" in background_type_text:
                background_type = "image"
            else:
                background_type = "original"
            
            background_path = ""
            if hasattr(self.background_path_label, 'toolTip') and self.background_path_label.toolTip():
                background_path = self.background_path_label.toolTip()
            
            self.config.update_config('postprocessing',
                output_format=self.output_format_combo.currentText().split(' ')[0],
                use_background=self.use_background_cb.isChecked(),
                background_type=background_type,
                background_path=background_path,
                blur_strength=float(self.blur_strength_slider.value()),
                video_quality=self.video_quality_combo.currentText().split(' ')[0].lower(),
                video_codec=self.video_codec_combo.currentText().split(' ')[0]
            )
            
            self.log_message("Конфигурация сохранена")
            QMessageBox.information(self, "Успех", "Настройки сохранены!")
            
        except Exception as e:
            self.log_message(f"Ошибка сохранения конфигурации: {e}")
            QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить настройки: {e}")
    
    def add_video_files(self):
        """Добавление видео файлов через диалог."""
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
        """Очистка списка видео."""
        self.video_list.clear()
        self.log_message("Список видео очищен")
    
    def clear_log(self):
        """Очистка лога."""
        self.log_text.clear()
    
    def log_message(self, message: str):
        """Добавление сообщения в лог."""
        from datetime import datetime
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
        self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())
    
    def toggle_background_options(self, enabled: bool):
        """Переключение доступности опций фона."""
        self.background_type_combo.setEnabled(enabled)
        self.select_background_btn.setEnabled(enabled and self.background_type_combo.currentText() != "Оригинальное видео (размытое)")
        self.blur_strength_slider.setEnabled(enabled)
        self.blur_value_label.setEnabled(enabled)
    
    def on_background_type_changed(self, background_type: str):
        """Обработка изменения типа фона."""
        is_custom = background_type != "Оригинальное видео (размытое)"
        self.select_background_btn.setEnabled(is_custom)
        self.background_path_label.setEnabled(is_custom)
        
        if not is_custom:
            self.background_path_label.setText("Файл не выбран")
            self.background_path_label.setStyleSheet("color: #7f8c8d; font-style: italic;")
    
    def select_background_file(self):
        """Выбор пользовательского файла фона."""
        background_type = self.background_type_combo.currentText()
        
        if "видео" in background_type:
            file_filter = "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.m4v);;All Files (*)"
            dialog_title = "Выберите видео файл для фона"
        else:
            file_filter = "Image Files (*.jpg *.jpeg *.png *.bmp *.gif *.tiff *.webp);;All Files (*)"
            dialog_title = "Выберите изображение для фона"
        
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            dialog_title,
            "",
            file_filter
        )
        
        if file_path:
            # Проверяем файл
            if self.validate_background_file(file_path, background_type):
                self.background_path_label.setText(os.path.basename(file_path))
                self.background_path_label.setStyleSheet("color: #27ae60; font-weight: bold;")
                self.background_path_label.setToolTip(file_path)
                self.log_message(f"Выбран файл фона: {os.path.basename(file_path)}")
            else:
                self.background_path_label.setText("Файл не подходит")
                self.background_path_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
    
    def validate_background_file(self, file_path: str, background_type: str) -> bool:
        """Валидация файла фона."""
        try:
            if "изображение" in background_type:
                # Проверяем размер изображения
                try:
                    from PIL import Image
                    with Image.open(file_path) as img:
                        width, height = img.size
                        
                        # Получаем требуемый формат
                        output_format = self.output_format_combo.currentText().split(' ')[0]
                        
                        if output_format == "9:16":
                            expected_ratio = 9/16
                        elif output_format == "1:1":
                            expected_ratio = 1.0
                        else:  # 16:9
                            expected_ratio = 16/9
                        
                        actual_ratio = width / height
                        ratio_diff = abs(actual_ratio - expected_ratio) / expected_ratio
                        
                        if ratio_diff > 0.1:  # Допускаем 10% отклонение
                            QMessageBox.warning(
                                self, 
                                "Неподходящий размер", 
                                f"Изображение должно иметь соотношение сторон {output_format}.\n"
                                f"Текущее соотношение: {width}x{height} ({actual_ratio:.2f})"
                            )
                            return False
                except ImportError:
                    # Если PIL недоступен, просто предупреждаем пользователя
                    QMessageBox.information(
                        self,
                        "Информация",
                        "Библиотека Pillow не установлена. Размер изображения не будет проверен.\n"
                        "Убедитесь, что изображение имеет правильное соотношение сторон."
                    )
            
            return True
            
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось проверить файл: {e}")
            return False
    
    def update_blur_value(self, value: int):
        """Обновление значения размытия."""
        self.blur_value_label.setText(str(value))
    
    def start_processing(self):
        """Запуск обработки видео."""
        if self.video_list.count() == 0:
            QMessageBox.warning(self, "Предупреждение", "Добавьте видео файлы для обработки")
            return
        
        # Сохраняем текущие настройки
        self.save_config()
        
        # Получаем список файлов
        video_files = []
        for i in range(self.video_list.count()):
            item = self.video_list.item(i)
            video_files.append(item.data(Qt.UserRole))
        
        # Блокируем кнопку запуска
        self.start_btn.setEnabled(False)
        self.start_btn.setText("⏳ Обработка...")
        
        # Настраиваем прогресс-бар
        self.progress_bar.setMaximum(len(video_files))
        self.progress_bar.setValue(0)
        
        # Запускаем поток обработки
        self.processing_thread = VideoProcessingThread(video_files, self.config)
        self.processing_thread.progress_updated.connect(self.update_progress)
        self.processing_thread.log_message.connect(self.log_message)
        self.processing_thread.finished.connect(self.processing_finished)
        self.processing_thread.error_occurred.connect(self.processing_error)
        self.processing_thread.start()
    
    def update_progress(self, current: int, message: str):
        """Обновление прогресса."""
        self.progress_bar.setValue(current)
        self.progress_label.setText(f"Обработка: {message}")
    
    def processing_finished(self):
        """Завершение обработки."""
        self.start_btn.setEnabled(True)
        self.start_btn.setText("🚀 Начать обработку")
        self.progress_label.setText("Обработка завершена!")
        QMessageBox.information(self, "Успех", "Все видео успешно обработаны!")
    
    def processing_error(self, error_message: str):
        """Обработка ошибки."""
        self.start_btn.setEnabled(True)
        self.start_btn.setText("🚀 Начать обработку")
        self.progress_label.setText("Ошибка обработки")
        QMessageBox.critical(self, "Ошибка", f"Произошла ошибка: {error_message}")
    
    def closeEvent(self, event):
        """Обработка закрытия приложения."""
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
