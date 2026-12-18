"""
Конфигурация приложения.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import json
import os
from pathlib import Path
from .module_loader import check_ai_dependencies


@dataclass
class TranscriptionConfig:
    """Конфигурация модуля транскрибации."""
    model_size: str = "base"
    language: str = "ru"
    word_timestamps: bool = True


@dataclass
class AudioAnalysisConfig:
    """Конфигурация модуля анализа аудио."""
    sample_rate: int = 22050
    hop_length: int = 512
    silence_threshold: float = 0.01


@dataclass
class SegmentationConfig:
    """Конфигурация модуля сегментации."""
    min_length: float = 30.0
    max_length: float = 120.0
    interest_threshold: float = 0.6
    overlap_threshold: float = 10.0
    speed: float = 1.0


@dataclass
class ProcessingConfig:
    """Конфигурация обработки видео."""
    enable_transcription: bool = True
    enable_audio_analysis: bool = True
    enable_smart_segmentation: bool = True
    enable_scene_detection: bool = True
    scene_threshold: float = 30.0
    fallback_mode: bool = False  # Режим без ИИ-зависимостей


@dataclass
class PostProcessingConfig:
    """Конфигурация постобработки видео."""
    # Формат выходного видео
    output_format: str = "9:16"  # "9:16", "1:1", "16:9"
    
    # Настройки фона
    use_background: bool = True  # Использовать фоновое видео/изображение
    background_type: str = "video"  # "video", "image", "none"
    background_path: str = ""  # Путь к пользовательскому фону
    blur_strength: float = 30.0  # Сила размытия (0-100)
    
    # Настройки основного видео (для формата 9:16)
    main_video_ratio: str = "1:1"  # "1:1", "16:9", "4:3" - соотношение основного видео
    main_video_size: float = 0.8  # Размер основного видео относительно фона (0.1-1.0)
    main_video_position: str = "center"  # "center", "top", "bottom" - позиция основного видео
    
    # Настройки субтитров удалены
    
    # Качество видео
    video_quality: str = "high"  # "low", "medium", "high"
    video_codec: str = "libx264"


class Config:
    """Главный класс конфигурации."""
    
    def __init__(self, config_file: str = "config.json"):
        """
        Инициализация конфигурации.
        
        Args:
            config_file: Путь к файлу конфигурации
        """
        self.config_file = config_file
        self.transcription = TranscriptionConfig()
        self.audio_analysis = AudioAnalysisConfig()
        self.segmentation = SegmentationConfig()
        self.processing = ProcessingConfig()
        self.postprocessing = PostProcessingConfig()
        
        # Проверяем доступность ИИ-зависимостей
        self._check_dependencies()
        
        # Загружаем конфигурацию из файла, если существует
        self.load_config()
    
    def _check_dependencies(self):
        """Проверка доступности зависимостей и настройка fallback режима."""
        try:
            ai_deps = check_ai_dependencies()
            missing_deps = [name for name, available in ai_deps.items() if not available]
            
            if missing_deps:
                print(f"⚠️  Отсутствуют ИИ-зависимости: {', '.join(missing_deps)}")
                print("🔄 Включен fallback режим (только детекция сцен)")
                self.processing.fallback_mode = True
                self.processing.enable_transcription = False
                self.processing.enable_audio_analysis = False
                self.processing.enable_smart_segmentation = False
            else:
                print("✅ Все ИИ-зависимости доступны")
                
        except Exception as e:
            print(f"⚠️  Ошибка проверки зависимостей: {e}")
            print("🔄 Включен fallback режим")
            self.processing.fallback_mode = True
    
    def load_config(self):
        """Загрузка конфигурации из файла."""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Обновляем конфигурации
                if 'transcription' in data:
                    self._update_dataclass(self.transcription, data['transcription'])
                
                if 'audio_analysis' in data:
                    self._update_dataclass(self.audio_analysis, data['audio_analysis'])
                
                if 'segmentation' in data:
                    self._update_dataclass(self.segmentation, data['segmentation'])
                
                if 'processing' in data:
                    self._update_dataclass(self.processing, data['processing'])
                
                if 'postprocessing' in data:
                    self._update_dataclass(self.postprocessing, data['postprocessing'])
                
                print(f"Конфигурация загружена из {self.config_file}")
            else:
                print(f"Файл конфигурации {self.config_file} не найден, используются значения по умолчанию")
                
        except Exception as e:
            print(f"Ошибка загрузки конфигурации: {e}")
    
    def save_config(self):
        """Сохранение конфигурации в файл."""
        try:
            data = {
                'transcription': self._dataclass_to_dict(self.transcription),
                'audio_analysis': self._dataclass_to_dict(self.audio_analysis),
                'segmentation': self._dataclass_to_dict(self.segmentation),
                'processing': self._dataclass_to_dict(self.processing),
                'postprocessing': self._dataclass_to_dict(self.postprocessing)
            }
            
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"Конфигурация сохранена в {self.config_file}")
            
        except Exception as e:
            print(f"Ошибка сохранения конфигурации: {e}")
    
    def _update_dataclass(self, obj, data: Dict[str, Any]):
        """Обновление dataclass из словаря."""
        for key, value in data.items():
            if hasattr(obj, key):
                setattr(obj, key, value)
    
    def _dataclass_to_dict(self, obj) -> Dict[str, Any]:
        """Преобразование dataclass в словарь."""
        return {
            field.name: getattr(obj, field.name)
            for field in obj.__dataclass_fields__.values()
        }
    
    def get_all_config(self) -> Dict[str, Any]:
        """Получение всей конфигурации в виде словаря."""
        return {
            'transcription': self._dataclass_to_dict(self.transcription),
            'audio_analysis': self._dataclass_to_dict(self.audio_analysis),
            'segmentation': self._dataclass_to_dict(self.segmentation),
            'processing': self._dataclass_to_dict(self.processing),
            'postprocessing': self._dataclass_to_dict(self.postprocessing)
        }
    
    def update_config(self, section: str, **kwargs):
        """
        Обновление конфигурации.
        
        Args:
            section: Секция конфигурации ('transcription', 'audio_analysis', 'segmentation', 'processing')
            **kwargs: Параметры для обновления
        """
        if section == 'transcription':
            self._update_dataclass(self.transcription, kwargs)
        elif section == 'audio_analysis':
            self._update_dataclass(self.audio_analysis, kwargs)
        elif section == 'segmentation':
            self._update_dataclass(self.segmentation, kwargs)
        elif section == 'processing':
            self._update_dataclass(self.processing, kwargs)
        elif section == 'postprocessing':
            self._update_dataclass(self.postprocessing, kwargs)
        else:
            raise ValueError(f"Неизвестная секция конфигурации: {section}")
        
        # Автоматически сохраняем изменения
        self.save_config()
