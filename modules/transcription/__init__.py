"""
Модуль транскрибации для преобразования аудио/видео в текст с таймкодами.
Использует Whisper для распознавания речи.
"""

from .whisper_transcriber import WhisperTranscriber

__all__ = ['WhisperTranscriber']
