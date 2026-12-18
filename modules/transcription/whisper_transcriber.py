"""
Модуль транскрибации с использованием Whisper.
Преобразует аудио/видео в текст с точными таймкодами.
"""

import os
import tempfile
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import whisper
from loguru import logger


class WhisperTranscriber:
    """Класс для транскрибации аудио/видео с использованием Whisper."""
    
    def __init__(self, model_size: str = "base", language: str = "ru"):
        """
        Инициализация транскрибера.
        
        Args:
            model_size: Размер модели Whisper ("tiny", "base", "small", "medium", "large")
            language: Язык для распознавания ("ru", "en", "auto")
        """
        self.model_size = model_size
        self.language = language
        self.model = None
        self.ffmpeg_path = None
        
        # Пути к FFmpeg (из корневой папки проекта)
        script_dir = Path(__file__).parent.parent.parent
        self.ffmpeg_path = script_dir / "ffmpeg.exe"
        
        logger.info(f"Инициализация WhisperTranscriber с моделью {model_size}, язык: {language}")
    
    def load_model(self):
        """Загрузка модели Whisper."""
        try:
            logger.info(f"Загрузка модели Whisper: {self.model_size}")
            self.model = whisper.load_model(self.model_size)
            logger.success("Модель Whisper успешно загружена")
        except Exception as e:
            logger.error(f"Ошибка загрузки модели Whisper: {e}")
            raise
    
    def extract_audio(self, video_path: str) -> str:
        """
        Извлечение аудио из видео файла.
        
        Args:
            video_path: Путь к видео файлу
            
        Returns:
            Путь к временному аудио файлу
        """
        try:
            # Создаем временный файл для аудио
            temp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_audio_path = temp_audio.name
            temp_audio.close()
            
            # Извлекаем аудио с помощью FFmpeg
            cmd = [
                str(self.ffmpeg_path),
                "-i", video_path,
                "-vn",  # Без видео
                "-acodec", "pcm_s16le",  # 16-bit PCM
                "-ar", "16000",  # Частота дискретизации 16kHz
                "-ac", "1",  # Моно
                "-y",  # Перезаписать файл
                temp_audio_path
            ]
            
            logger.info(f"Извлечение аудио из {video_path}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, cmd, result.stderr)
            
            logger.success(f"Аудио извлечено: {temp_audio_path}")
            return temp_audio_path
            
        except Exception as e:
            logger.error(f"Ошибка извлечения аудио: {e}")
            raise
    
    def transcribe(self, audio_path: str) -> List[Dict]:
        """
        Транскрибация аудио файла.
        
        Args:
            audio_path: Путь к аудио файлу
            
        Returns:
            Список сегментов с текстом и таймкодами
        """
        try:
            if self.model is None:
                self.load_model()
            
            logger.info(f"Начало транскрибации: {audio_path}")
            
            # Параметры для транскрибации
            transcribe_options = {
                "language": self.language if self.language != "auto" else None,
                "word_timestamps": True,
                "verbose": False
            }
            
            # Выполняем транскрибацию
            result = self.model.transcribe(audio_path, **transcribe_options)
            
            # Формируем результат
            segments = []
            for segment in result["segments"]:
                segment_data = {
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"].strip(),
                    "words": []
                }
                
                # Добавляем слова с таймкодами, если доступны
                if "words" in segment:
                    for word in segment["words"]:
                        segment_data["words"].append({
                            "word": word["word"],
                            "start": word["start"],
                            "end": word["end"],
                            "probability": word.get("probability", 0.0)
                        })
                
                segments.append(segment_data)
            
            logger.success(f"Транскрибация завершена. Найдено {len(segments)} сегментов")
            return segments
            
        except Exception as e:
            logger.error(f"Ошибка транскрибации: {e}")
            raise
    
    def transcribe_video(self, video_path: str) -> List[Dict]:
        """
        Транскрибация видео файла.
        
        Args:
            video_path: Путь к видео файлу
            
        Returns:
            Список сегментов с текстом и таймкодами
        """
        temp_audio_path = None
        try:
            # Извлекаем аудио
            temp_audio_path = self.extract_audio(video_path)
            
            # Транскрибируем аудио
            segments = self.transcribe(temp_audio_path)
            
            return segments
            
        finally:
            # Удаляем временный аудио файл
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.unlink(temp_audio_path)
                    logger.debug(f"Временный файл удален: {temp_audio_path}")
                except Exception as e:
                    logger.warning(f"Не удалось удалить временный файл {temp_audio_path}: {e}")
    
    def get_available_models(self) -> List[str]:
        """Получение списка доступных моделей Whisper."""
        return ["tiny", "base", "small", "medium", "large"]
    
    def get_available_languages(self) -> List[str]:
        """Получение списка поддерживаемых языков."""
        return [
            "auto", "ru", "en", "es", "fr", "de", "it", "pt", "ja", "ko", "zh",
            "ar", "hi", "th", "vi", "tr", "pl", "nl", "sv", "da", "no", "fi"
        ]
    
    def cleanup(self):
        """Очистка ресурсов."""
        if self.model is not None:
            del self.model
            self.model = None
            logger.info("Модель Whisper выгружена из памяти")
