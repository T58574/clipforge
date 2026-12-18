"""
Модуль анализа аудио для анализа тона речи.
Использует librosa для анализа громкости, интонации, пауз и скорости речи.
"""

import os
import tempfile
import subprocess
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import librosa
from loguru import logger

# Опциональный импорт matplotlib для визуализации
try:
    import matplotlib
    matplotlib.use('Agg')  # Используем неинтерактивный бэкенд
    import librosa.display
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    # Не логируем предупреждение, так как matplotlib не критичен для работы


class AudioAnalyzer:
    """Класс для анализа аудио и извлечения характеристик речи."""
    
    def __init__(self, sample_rate: int = 22050, hop_length: int = 512):
        """
        Инициализация анализатора аудио.
        
        Args:
            sample_rate: Частота дискретизации
            hop_length: Размер шага для анализа
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.ffmpeg_path = None
        
        # Пути к FFmpeg (из корневой папки проекта)
        script_dir = Path(__file__).parent.parent.parent
        self.ffmpeg_path = script_dir / "ffmpeg.exe"
        
        logger.info(f"Инициализация AudioAnalyzer, sample_rate: {sample_rate}")
    
    def extract_audio_from_video(self, video_path: str) -> str:
        """
        Извлечение аудио из видео файла для анализа.
        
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
                "-ar", str(self.sample_rate),  # Частота дискретизации
                "-ac", "1",  # Моно
                "-y",  # Перезаписать файл
                temp_audio_path
            ]
            
            logger.info(f"Извлечение аудио для анализа из {video_path}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, cmd, result.stderr)
            
            logger.success(f"Аудио для анализа извлечено: {temp_audio_path}")
            return temp_audio_path
            
        except Exception as e:
            logger.error(f"Ошибка извлечения аудио для анализа: {e}")
            raise
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Загрузка аудио файла.
        
        Args:
            audio_path: Путь к аудио файлу
            
        Returns:
            Кортеж (аудио данные, частота дискретизации)
        """
        try:
            logger.info(f"Загрузка аудио: {audio_path}")
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            logger.success(f"Аудио загружено: {len(y)} сэмплов, {sr} Hz")
            return y, sr
        except Exception as e:
            logger.error(f"Ошибка загрузки аудио: {e}")
            raise
    
    def analyze_volume(self, y: np.ndarray, sr: int) -> Dict:
        """
        Анализ громкости аудио.
        
        Args:
            y: Аудио данные
            sr: Частота дискретизации
            
        Returns:
            Словарь с характеристиками громкости
        """
        try:
            logger.info("Анализ громкости...")
            
            # RMS (Root Mean Square) энергия
            rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
            
            # Спектральный центроид (яркость звука)
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=self.hop_length)[0]
            
            # Спектральная полоса пропускания
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=self.hop_length)[0]
            
            # Временные метки
            times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=self.hop_length)
            
            volume_analysis = {
                "times": times.tolist(),
                "rms": rms.tolist(),
                "spectral_centroids": spectral_centroids.tolist(),
                "spectral_bandwidth": spectral_bandwidth.tolist(),
                "mean_rms": float(np.mean(rms)),
                "max_rms": float(np.max(rms)),
                "min_rms": float(np.min(rms)),
                "std_rms": float(np.std(rms))
            }
            
            logger.success("Анализ громкости завершен")
            return volume_analysis
            
        except Exception as e:
            logger.error(f"Ошибка анализа громкости: {e}")
            raise
    
    def analyze_pitch(self, y: np.ndarray, sr: int) -> Dict:
        """
        Анализ высоты тона (интонации).
        
        Args:
            y: Аудио данные
            sr: Частота дискретизации
            
        Returns:
            Словарь с характеристиками высоты тона
        """
        try:
            logger.info("Анализ высоты тона...")
            
            # Извлечение основной частоты (F0)
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y, 
                fmin=librosa.note_to_hz('C2'), 
                fmax=librosa.note_to_hz('C7'),
                sr=sr,
                hop_length=self.hop_length
            )
            
            # Временные метки
            times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=self.hop_length)
            
            # Фильтруем только вокальные сегменты
            f0_clean = f0.copy()
            f0_clean[~voiced_flag] = np.nan
            
            pitch_analysis = {
                "times": times.tolist(),
                "f0": f0.tolist(),
                "f0_clean": [float(x) if not np.isnan(x) else None for x in f0_clean],
                "voiced_flag": voiced_flag.tolist(),
                "voiced_probs": voiced_probs.tolist(),
                "mean_f0": float(np.nanmean(f0_clean)) if np.any(~np.isnan(f0_clean)) else 0.0,
                "std_f0": float(np.nanstd(f0_clean)) if np.any(~np.isnan(f0_clean)) else 0.0,
                "f0_range": [float(np.nanmin(f0_clean)), float(np.nanmax(f0_clean))] if np.any(~np.isnan(f0_clean)) else [0.0, 0.0]
            }
            
            logger.success("Анализ высоты тона завершен")
            return pitch_analysis
            
        except Exception as e:
            logger.error(f"Ошибка анализа высоты тона: {e}")
            raise
    
    def detect_pauses(self, y: np.ndarray, sr: int, silence_threshold: float = 0.01) -> List[Dict]:
        """
        Детекция пауз в речи.
        
        Args:
            y: Аудио данные
            sr: Частота дискретизации
            silence_threshold: Порог тишины
            
        Returns:
            Список пауз с временными метками
        """
        try:
            logger.info(f"Детекция пауз (порог: {silence_threshold})...")
            
            # RMS энергия
            rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
            
            # Временные метки
            times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=self.hop_length)
            
            # Находим сегменты тишины
            silence_mask = rms < silence_threshold
            
            # Группируем соседние тихие сегменты
            pauses = []
            in_pause = False
            pause_start = 0
            
            for i, is_silent in enumerate(silence_mask):
                if is_silent and not in_pause:
                    # Начало паузы
                    pause_start = times[i]
                    in_pause = True
                elif not is_silent and in_pause:
                    # Конец паузы
                    pause_end = times[i]
                    pause_duration = pause_end - pause_start
                    
                    if pause_duration > 0.1:  # Минимальная длительность паузы
                        pauses.append({
                            "start": float(pause_start),
                            "end": float(pause_end),
                            "duration": float(pause_duration)
                        })
                    
                    in_pause = False
            
            # Обрабатываем паузу в конце, если есть
            if in_pause:
                pause_end = times[-1]
                pause_duration = pause_end - pause_start
                if pause_duration > 0.1:
                    pauses.append({
                        "start": float(pause_start),
                        "end": float(pause_end),
                        "duration": float(pause_duration)
                    })
            
            logger.success(f"Найдено {len(pauses)} пауз")
            return pauses
            
        except Exception as e:
            logger.error(f"Ошибка детекции пауз: {e}")
            raise
    
    def analyze_speech_rate(self, y: np.ndarray, sr: int) -> Dict:
        """
        Анализ скорости речи.
        
        Args:
            y: Аудио данные
            sr: Частота дискретизации
            
        Returns:
            Словарь с характеристиками скорости речи
        """
        try:
            logger.info("Анализ скорости речи...")
            
            # Детекция начала и конца речи (onset detection)
            onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=self.hop_length)
            onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=self.hop_length)
            
            # Подсчет слогов (приблизительно по пикам энергии)
            rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
            times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=self.hop_length)
            
            # Находим пики RMS (потенциальные слоги)
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(rms, height=np.mean(rms) * 0.5, distance=sr//self.hop_length//10)
            syllable_times = times[peaks]
            
            # Общая длительность
            total_duration = len(y) / sr
            
            # Подсчет метрик
            speech_rate_analysis = {
                "total_duration": float(total_duration),
                "onset_count": len(onset_times),
                "syllable_count": len(syllable_times),
                "onsets_per_second": len(onset_times) / total_duration if total_duration > 0 else 0,
                "syllables_per_second": len(syllable_times) / total_duration if total_duration > 0 else 0,
                "onset_times": onset_times.tolist(),
                "syllable_times": syllable_times.tolist()
            }
            
            logger.success("Анализ скорости речи завершен")
            return speech_rate_analysis
            
        except Exception as e:
            logger.error(f"Ошибка анализа скорости речи: {e}")
            raise
    
    def analyze_audio(self, audio_path: str, silence_threshold: float = 0.01) -> Dict:
        """
        Полный анализ аудио файла.
        
        Args:
            audio_path: Путь к аудио файлу
            silence_threshold: Порог тишины для детекции пауз
            
        Returns:
            Словарь с результатами анализа
        """
        try:
            logger.info(f"Начало полного анализа аудио: {audio_path}")
            
            # Загружаем аудио
            y, sr = self.load_audio(audio_path)
            
            # Выполняем все виды анализа
            volume_analysis = self.analyze_volume(y, sr)
            pitch_analysis = self.analyze_pitch(y, sr)
            pauses = self.detect_pauses(y, sr, silence_threshold)
            speech_rate = self.analyze_speech_rate(y, sr)
            
            # Объединяем результаты
            analysis_result = {
                "audio_info": {
                    "duration": float(len(y) / sr),
                    "sample_rate": sr,
                    "samples": len(y)
                },
                "volume": volume_analysis,
                "pitch": pitch_analysis,
                "pauses": pauses,
                "speech_rate": speech_rate
            }
            
            logger.success("Полный анализ аудио завершен")
            return analysis_result
            
        except Exception as e:
            logger.error(f"Ошибка полного анализа аудио: {e}")
            raise
    
    def analyze_video_audio(self, video_path: str, silence_threshold: float = 0.01) -> Dict:
        """
        Анализ аудио из видео файла.
        
        Args:
            video_path: Путь к видео файлу
            silence_threshold: Порог тишины для детекции пауз
            
        Returns:
            Словарь с результатами анализа
        """
        temp_audio_path = None
        try:
            # Извлекаем аудио
            temp_audio_path = self.extract_audio_from_video(video_path)
            
            # Анализируем аудио
            analysis_result = self.analyze_audio(temp_audio_path, silence_threshold)
            
            return analysis_result
            
        finally:
            # Удаляем временный аудио файл
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.unlink(temp_audio_path)
                    logger.debug(f"Временный файл удален: {temp_audio_path}")
                except Exception as e:
                    logger.warning(f"Не удалось удалить временный файл {temp_audio_path}: {e}")
