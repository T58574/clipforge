"""
Модуль сегментации видео для определения интересных сегментов.
Использует данные из Whisper и анализа аудио для умной нарезки видео.
"""

from .smart_segmenter import SmartSegmenter

__all__ = ['SmartSegmenter']
