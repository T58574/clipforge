"""
Модуль умной сегментации видео.
Определяет интересные сегменты на основе транскрипции и анализа аудио.
"""

import os
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
from loguru import logger


class SmartSegmenter:
    """Класс для умной сегментации видео на основе анализа контента."""
    
    def __init__(self, ffmpeg_path: Optional[str] = None):
        """
        Инициализация сегментатора.
        
        Args:
            ffmpeg_path: Путь к FFmpeg (если None, используется из корневой папки)
        """
        if ffmpeg_path is None:
            script_dir = Path(__file__).parent.parent.parent
            self.ffmpeg_path = script_dir / "ffmpeg.exe"
        else:
            self.ffmpeg_path = Path(ffmpeg_path)
        
        logger.info(f"Инициализация SmartSegmenter, FFmpeg: {self.ffmpeg_path}")
    
    def calculate_interest_score(self, 
                               transcription_segments: List[Dict],
                               audio_analysis: Dict,
                               start_time: float,
                               end_time: float) -> float:
        """
        Вычисление оценки интереса для сегмента.
        
        Args:
            transcription_segments: Сегменты транскрипции
            audio_analysis: Результаты анализа аудио
            start_time: Начальное время сегмента
            end_time: Конечное время сегмента
            
        Returns:
            Оценка интереса (0.0 - 1.0)
        """
        try:
            score = 0.0
            
            # 1. Анализ текстового контента (40% веса)
            text_score = self._analyze_text_content(transcription_segments, start_time, end_time)
            score += text_score * 0.4
            
            # 2. Анализ громкости и энергии (25% веса)
            volume_score = self._analyze_volume_content(audio_analysis, start_time, end_time)
            score += volume_score * 0.25
            
            # 3. Анализ интонации (20% веса)
            pitch_score = self._analyze_pitch_content(audio_analysis, start_time, end_time)
            score += pitch_score * 0.2
            
            # 4. Анализ пауз (15% веса)
            pause_score = self._analyze_pause_content(audio_analysis, start_time, end_time)
            score += pause_score * 0.15
            
            return min(1.0, max(0.0, score))
            
        except Exception as e:
            logger.error(f"Ошибка вычисления оценки интереса: {e}")
            return 0.5  # Средняя оценка при ошибке
    
    def _analyze_text_content(self, segments: List[Dict], start_time: float, end_time: float) -> float:
        """Анализ текстового контента сегмента."""
        try:
            # Находим сегменты в указанном временном диапазоне
            relevant_segments = [
                seg for seg in segments 
                if seg["start"] >= start_time and seg["end"] <= end_time
            ]
            
            if not relevant_segments:
                return 0.0
            
            # Подсчитываем метрики
            total_text = " ".join([seg["text"] for seg in relevant_segments])
            word_count = len(total_text.split())
            char_count = len(total_text)
            
            # Оценка на основе длины текста (больше текста = больше информации)
            text_density = word_count / (end_time - start_time) if end_time > start_time else 0
            
            # Нормализуем оценку (0-1)
            normalized_score = min(1.0, text_density / 3.0)  # 3 слова в секунду = максимум
            
            # Бонус за наличие слов
            if word_count > 0:
                normalized_score = max(0.1, normalized_score)
            
            return normalized_score
            
        except Exception as e:
            logger.error(f"Ошибка анализа текстового контента: {e}")
            return 0.0
    
    def _analyze_volume_content(self, audio_analysis: Dict, start_time: float, end_time: float) -> float:
        """Анализ громкости сегмента."""
        try:
            volume_data = audio_analysis.get("volume", {})
            times = volume_data.get("times", [])
            rms_values = volume_data.get("rms", [])
            
            if not times or not rms_values:
                return 0.5
            
            # Находим индексы для временного диапазона
            start_idx = self._find_time_index(times, start_time)
            end_idx = self._find_time_index(times, end_time)
            
            if start_idx >= end_idx:
                return 0.0
            
            # Анализируем RMS в сегменте
            segment_rms = rms_values[start_idx:end_idx]
            if not segment_rms:
                return 0.0
            
            # Вычисляем метрики
            mean_rms = np.mean(segment_rms)
            max_rms = np.max(segment_rms)
            rms_variance = np.var(segment_rms)
            
            # Оценка на основе средней громкости и вариативности
            volume_score = min(1.0, mean_rms * 10)  # Нормализация
            variance_bonus = min(0.3, rms_variance * 100)  # Бонус за вариативность
            
            return min(1.0, volume_score + variance_bonus)
            
        except Exception as e:
            logger.error(f"Ошибка анализа громкости: {e}")
            return 0.5
    
    def _analyze_pitch_content(self, audio_analysis: Dict, start_time: float, end_time: float) -> float:
        """Анализ интонации сегмента."""
        try:
            pitch_data = audio_analysis.get("pitch", {})
            times = pitch_data.get("times", [])
            f0_clean = pitch_data.get("f0_clean", [])
            
            if not times or not f0_clean:
                return 0.5
            
            # Находим индексы для временного диапазона
            start_idx = self._find_time_index(times, start_time)
            end_idx = self._find_time_index(times, end_time)
            
            if start_idx >= end_idx:
                return 0.0
            
            # Фильтруем валидные значения F0
            segment_f0 = [f0 for f0 in f0_clean[start_idx:end_idx] if f0 is not None]
            
            if not segment_f0:
                return 0.0
            
            # Вычисляем метрики интонации
            f0_array = np.array(segment_f0)
            f0_range = np.max(f0_array) - np.min(f0_array)
            f0_variance = np.var(f0_array)
            
            # Оценка на основе диапазона и вариативности интонации
            range_score = min(1.0, f0_range / 200)  # Нормализация диапазона
            variance_score = min(0.5, f0_variance / 1000)  # Нормализация вариативности
            
            return min(1.0, range_score + variance_score)
            
        except Exception as e:
            logger.error(f"Ошибка анализа интонации: {e}")
            return 0.5
    
    def _analyze_pause_content(self, audio_analysis: Dict, start_time: float, end_time: float) -> float:
        """Анализ пауз в сегменте."""
        try:
            pauses = audio_analysis.get("pauses", [])
            
            # Находим паузы в сегменте
            segment_pauses = [
                pause for pause in pauses
                if pause["start"] >= start_time and pause["end"] <= end_time
            ]
            
            # Вычисляем общую длительность пауз
            total_pause_duration = sum(pause["duration"] for pause in segment_pauses)
            segment_duration = end_time - start_time
            
            if segment_duration <= 0:
                return 0.0
            
            # Оценка: меньше пауз = выше оценка
            pause_ratio = total_pause_duration / segment_duration
            pause_score = max(0.0, 1.0 - pause_ratio * 2)  # Штраф за паузы
            
            return pause_score
            
        except Exception as e:
            logger.error(f"Ошибка анализа пауз: {e}")
            return 0.5
    
    def _find_time_index(self, times: List[float], target_time: float) -> int:
        """Поиск индекса времени в списке."""
        for i, time in enumerate(times):
            if time >= target_time:
                return i
        return len(times) - 1
    
    def find_interesting_segments(self,
                                transcription_segments: List[Dict],
                                audio_analysis: Dict,
                                min_length: float = 30.0,
                                max_length: float = 120.0,
                                interest_threshold: float = 0.6,
                                overlap_threshold: float = 10.0) -> List[Dict]:
        """
        Поиск интересных сегментов в видео.
        
        Args:
            transcription_segments: Сегменты транскрипции
            audio_analysis: Результаты анализа аудио
            min_length: Минимальная длина сегмента
            max_length: Максимальная длина сегмента
            interest_threshold: Минимальный порог интереса
            overlap_threshold: Максимальное перекрытие между сегментами
            
        Returns:
            Список интересных сегментов
        """
        try:
            logger.info("Поиск интересных сегментов...")
            
            # Получаем общую длительность
            total_duration = audio_analysis.get("audio_info", {}).get("duration", 0)
            if total_duration <= 0:
                logger.warning("Не удалось определить длительность аудио")
                return []
            
            # Создаем кандидатов для сегментов
            candidates = []
            current_time = 0.0
            
            while current_time < total_duration:
                # Пробуем разные длины сегментов
                for length in [min_length, (min_length + max_length) / 2, max_length]:
                    end_time = min(current_time + length, total_duration)
                    
                    if end_time - current_time >= min_length:
                        score = self.calculate_interest_score(
                            transcription_segments, audio_analysis, current_time, end_time
                        )
                        
                        candidates.append({
                            "start": current_time,
                            "end": end_time,
                            "duration": end_time - current_time,
                            "interest_score": score
                        })
                
                # Переходим к следующему сегменту
                current_time += min_length / 2
            
            # Фильтруем по порогу интереса
            interesting_candidates = [
                c for c in candidates if c["interest_score"] >= interest_threshold
            ]
            
            # Убираем перекрывающиеся сегменты
            final_segments = self._remove_overlapping_segments(
                interesting_candidates, overlap_threshold
            )
            
            # Сортируем по времени начала для хронологического порядка
            final_segments.sort(key=lambda x: x["start"])
            
            logger.success(f"Найдено {len(final_segments)} интересных сегментов")
            return final_segments
            
        except Exception as e:
            logger.error(f"Ошибка поиска интересных сегментов: {e}")
            return []
    
    def _remove_overlapping_segments(self, segments: List[Dict], overlap_threshold: float) -> List[Dict]:
        """Удаление перекрывающихся сегментов."""
        if not segments:
            return []
        
        # Сортируем по времени начала
        segments.sort(key=lambda x: x["start"])
        
        result = []
        for segment in segments:
            # Проверяем перекрытие с последним добавленным сегментом
            if not result:
                result.append(segment)
            else:
                last_segment = result[-1]
                overlap = min(segment["end"], last_segment["end"]) - max(segment["start"], last_segment["start"])
                
                if overlap <= overlap_threshold:
                    result.append(segment)
                elif segment["interest_score"] > last_segment["interest_score"]:
                    # Заменяем предыдущий сегмент на более интересный
                    result[-1] = segment
        
        return result
    
    def cut_video_segment(self, 
                         input_video: str, 
                         output_path: str, 
                         start_time: float, 
                         end_time: float,
                         speed: float = 1.0) -> bool:
        """
        Нарезка сегмента видео.
        
        Args:
            input_video: Путь к исходному видео
            output_path: Путь для сохранения сегмента
            start_time: Время начала сегмента
            end_time: Время окончания сегмента
            speed: Скорость воспроизведения
            
        Returns:
            True если успешно, False иначе
        """
        try:
            duration = end_time - start_time
            
            # Создаем директорию для выходного файла
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Команда FFmpeg для нарезки
            cmd = [
                str(self.ffmpeg_path),
                "-ss", str(start_time),
                "-i", input_video,
                "-t", str(duration),
                "-c:v", "libx264",
                "-c:a", "aac",
                "-filter:a", f"atempo={speed}",
                "-y",  # Перезаписать файл
                output_path
            ]
            
            logger.info(f"Нарезка сегмента: {start_time:.2f}s - {end_time:.2f}s -> {output_path}")
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode != 0:
                logger.error(f"Ошибка нарезки: {result.stderr}")
                return False
            
            logger.success(f"Сегмент сохранен: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Ошибка нарезки сегмента: {e}")
            return False
    
    def process_video_with_smart_segmentation(self,
                                            video_path: str,
                                            transcription_segments: List[Dict],
                                            audio_analysis: Dict,
                                            output_dir: str,
                                            min_length: float = 30.0,
                                            max_length: float = 120.0,
                                            interest_threshold: float = 0.6,
                                            speed: float = 1.0) -> List[str]:
        """
        Полная обработка видео с умной сегментацией.
        
        Args:
            video_path: Путь к исходному видео
            transcription_segments: Сегменты транскрипции
            audio_analysis: Результаты анализа аудио
            output_dir: Директория для сохранения сегментов
            min_length: Минимальная длина сегмента
            max_length: Максимальная длина сегмента
            interest_threshold: Порог интереса
            speed: Скорость воспроизведения
            
        Returns:
            Список словарей с информацией о созданных сегментах
        """
        try:
            logger.info(f"Начало умной сегментации видео: {video_path}")
            
            # Создаем выходную директорию
            os.makedirs(output_dir, exist_ok=True)
            
            # Находим интересные сегменты
            interesting_segments = self.find_interesting_segments(
                transcription_segments, audio_analysis, min_length, max_length, interest_threshold
            )
            
            if not interesting_segments:
                logger.warning("Интересные сегменты не найдены")
                return []
            
            # Нарезаем сегменты
            created_segments = []
            for i, segment in enumerate(interesting_segments):
                output_path = os.path.join(output_dir, f"smart_clip_{i+1:03d}.mp4")
                
                success = self.cut_video_segment(
                    video_path, output_path, 
                    segment["start"], segment["end"], speed
                )
                
                if success:
                    segment_info = {
                        "path": output_path,
                        "filename": os.path.basename(output_path),
                        "start_time": segment["start"],
                        "end_time": segment["end"],
                        "duration": segment["duration"],
                        "interest_score": segment["interest_score"],
                        "type": "smart_segment",
                        "index": i + 1
                    }
                    created_segments.append(segment_info)
                    logger.info(f"Создан сегмент {i+1}/{len(interesting_segments)}: {segment['start']:.1f}s-{segment['end']:.1f}s -> {output_path}")
                else:
                    logger.error(f"Не удалось создать сегмент {i+1}: {segment['start']:.1f}s-{segment['end']:.1f}s -> {output_path}")
            
            logger.success(f"Умная сегментация завершена. Создано {len(created_segments)} сегментов")
            return created_segments
            
        except Exception as e:
            logger.error(f"Ошибка умной сегментации: {e}")
            return []
