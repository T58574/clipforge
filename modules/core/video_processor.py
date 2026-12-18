"""
Основной процессор видео, объединяющий все модули.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional
from loguru import logger

from .config import Config
from .module_loader import safe_import, module_loader


class VideoProcessor:
    """Главный класс для обработки видео с использованием всех модулей."""
    
    def __init__(self, config: Optional[Config] = None):
        """
        Инициализация процессора видео.
        
        Args:
            config: Конфигурация приложения
        """
        self.config = config or Config()
        
        # Инициализируем модули
        self.transcriber = None
        self.audio_analyzer = None
        self.segmenter = None
        self.postprocessor = None
        
        logger.info("Инициализация VideoProcessor")
    
    def initialize_modules(self):
        """Инициализация всех модулей с fallback режимом."""
        try:
            logger.info("Инициализация модулей...")
            
            # Проверяем fallback режим
            if self.config.processing.fallback_mode:
                logger.warning("Работа в fallback режиме - только детекция сцен")
                return
            
            # Проверяем доступность ИИ-зависимостей
            try:
                from ..core.module_loader import check_ai_dependencies, get_missing_dependencies
                missing_deps = get_missing_dependencies()
                
                if missing_deps:
                    logger.warning(f"Отсутствуют ИИ-зависимости: {', '.join(missing_deps)}")
                    logger.info("Автоматическое переключение в fallback режим")
                    self.config.processing.fallback_mode = True
                    self.config.processing.enable_transcription = False
                    self.config.processing.enable_audio_analysis = False
                    self.config.processing.enable_smart_segmentation = False
                    return
                    
            except Exception as e:
                logger.warning(f"Не удалось проверить зависимости: {e}")
                logger.info("Переключение в fallback режим для безопасности")
                self.config.processing.fallback_mode = True
                self.config.processing.enable_transcription = False
                self.config.processing.enable_audio_analysis = False
                self.config.processing.enable_smart_segmentation = False
                return
            
            # Инициализируем транскрибер
            if self.config.processing.enable_transcription:
                try:
                    from ..transcription import WhisperTranscriber
                    self.transcriber = WhisperTranscriber(
                        model_size=self.config.transcription.model_size,
                        language=self.config.transcription.language
                    )
                    logger.info("Модуль транскрибации инициализирован")
                except Exception as e:
                    logger.error(f"Ошибка инициализации транскрибера: {e}")
                    self.config.processing.enable_transcription = False
            
            # Инициализируем анализатор аудио
            if self.config.processing.enable_audio_analysis:
                try:
                    from ..audio_analysis import AudioAnalyzer
                    self.audio_analyzer = AudioAnalyzer(
                        sample_rate=self.config.audio_analysis.sample_rate,
                        hop_length=self.config.audio_analysis.hop_length
                    )
                    logger.info("Модуль анализа аудио инициализирован")
                except Exception as e:
                    logger.error(f"Ошибка инициализации анализатора аудио: {e}")
                    self.config.processing.enable_audio_analysis = False
                    # Если анализ аудио недоступен, отключаем и умную сегментацию
                    if "matplotlib" in str(e).lower():
                        logger.warning("matplotlib недоступен - умная сегментация будет использовать только транскрипцию")
                        self.config.processing.enable_smart_segmentation = False
            
            # Инициализируем сегментатор
            if self.config.processing.enable_smart_segmentation:
                try:
                    from ..video_segmentation import SmartSegmenter
                    self.segmenter = SmartSegmenter()
                    logger.info("Модуль умной сегментации инициализирован")
                except Exception as e:
                    logger.error(f"Ошибка инициализации сегментатора: {e}")
                    self.config.processing.enable_smart_segmentation = False
            
            # Инициализируем постпроцессор
            try:
                from ..postprocessing import VideoPostProcessor
                self.postprocessor = VideoPostProcessor()
                logger.info("Модуль постобработки инициализирован")
            except Exception as e:
                logger.error(f"Ошибка инициализации постпроцессора: {e}")
                self.postprocessor = None
            
            # Проверяем, что хотя бы один модуль инициализирован
            if not (self.transcriber or self.audio_analyzer or self.segmenter):
                logger.warning("Ни один ИИ-модуль не инициализирован, переключение в fallback режим")
                self.config.processing.fallback_mode = True
                self.config.processing.enable_transcription = False
                self.config.processing.enable_audio_analysis = False
                self.config.processing.enable_smart_segmentation = False
            else:
                logger.success("Модули инициализированы")
            
        except Exception as e:
            logger.error(f"Ошибка инициализации модулей: {e}")
            # Переключаемся в fallback режим
            self.config.processing.fallback_mode = True
            self.config.processing.enable_transcription = False
            self.config.processing.enable_audio_analysis = False
            self.config.processing.enable_smart_segmentation = False
    
    def process_video(self, video_path: str, output_dir: str) -> Dict:
        """
        Полная обработка видео файла.
        
        Args:
            video_path: Путь к видео файлу
            output_dir: Директория для сохранения результатов
            
        Returns:
            Словарь с результатами обработки
        """
        try:
            logger.info(f"Начало обработки видео: {video_path}")
            
            # Инициализируем модули, если еще не инициализированы
            if not self.transcriber and not self.audio_analyzer and not self.segmenter:
                self.initialize_modules()
            
            # Создаем выходную директорию
            os.makedirs(output_dir, exist_ok=True)
            
            results = {
                "video_path": video_path,
                "output_dir": output_dir,
                "transcription": None,
                "audio_analysis": None,
                "segments": [],
                "success": False,
                "error": None
            }
            
            # Проверяем режим работы
            if self.config.processing.fallback_mode:
                logger.info("Работа в fallback режиме - только детекция сцен")
                
                # Fallback режим - только детекция сцен
                if self.config.processing.enable_scene_detection:
                    logger.info("Выполнение fallback сегментации (детекция сцен)...")
                    try:
                        segments = self._fallback_segmentation(video_path, output_dir)
                        results["segments"] = segments
                        logger.success(f"Fallback сегментация завершена: {len(segments)} сегментов")
                    except Exception as e:
                        logger.error(f"Ошибка fallback сегментации: {e}")
                        results["error"] = f"Ошибка fallback сегментации: {e}"
                        return results
                else:
                    logger.warning("Детекция сцен отключена в fallback режиме")
                    results["error"] = "Детекция сцен отключена в fallback режиме"
                    return results
                    
            else:
                # Полный режим с ИИ-модулями
                
                # 1. Транскрибация
                if self.transcriber and self.config.processing.enable_transcription:
                    logger.info("Выполнение транскрибации...")
                    try:
                        transcription_segments = self.transcriber.transcribe_video(video_path)
                        results["transcription"] = transcription_segments
                        logger.success(f"Транскрибация завершена: {len(transcription_segments)} сегментов")
                    except Exception as e:
                        logger.error(f"Ошибка транскрибации: {e}")
                        results["error"] = f"Ошибка транскрибации: {e}"
                        return results
                
                # 2. Анализ аудио
                if self.audio_analyzer and self.config.processing.enable_audio_analysis:
                    logger.info("Выполнение анализа аудио...")
                    try:
                        audio_analysis = self.audio_analyzer.analyze_video_audio(
                            video_path, 
                            self.config.audio_analysis.silence_threshold
                        )
                        results["audio_analysis"] = audio_analysis
                        logger.success("Анализ аудио завершен")
                    except Exception as e:
                        logger.error(f"Ошибка анализа аудио: {e}")
                        results["error"] = f"Ошибка анализа аудио: {e}"
                        return results
                
                # 3. Умная сегментация
                if (self.segmenter and 
                    self.config.processing.enable_smart_segmentation and 
                    results["transcription"]):
                    
                    logger.info("Выполнение умной сегментации...")
                    try:
                        # Создаем фиктивный анализ аудио если он недоступен
                        audio_analysis = results.get("audio_analysis", {})
                        if not audio_analysis:
                            logger.info("Анализ аудио недоступен, используем только транскрипцию для сегментации")
                            # Создаем минимальный анализ аудио на основе транскрипции
                            total_duration = max(seg["end"] for seg in results["transcription"]) if results["transcription"] else 0
                            audio_analysis = {
                                "audio_info": {"duration": total_duration},
                                "volume": {"times": [], "rms": []},
                                "pitch": {"times": [], "f0_clean": []},
                                "pauses": []
                            }
                        
                        segments = self.segmenter.process_video_with_smart_segmentation(
                            video_path=video_path,
                            transcription_segments=results["transcription"],
                            audio_analysis=audio_analysis,
                            output_dir=output_dir,
                            min_length=self.config.segmentation.min_length,
                            max_length=self.config.segmentation.max_length,
                            interest_threshold=self.config.segmentation.interest_threshold,
                            speed=self.config.segmentation.speed
                        )
                        results["segments"] = segments
                        logger.success(f"Умная сегментация завершена: {len(segments)} сегментов")
                    except Exception as e:
                        logger.error(f"Ошибка умной сегментации: {e}")
                        results["error"] = f"Ошибка умной сегментации: {e}"
                        return results
                
                # Если умная сегментация недоступна, используем fallback
                elif self.config.processing.enable_scene_detection:
                    logger.info("Умная сегментация недоступна, используем детекцию сцен...")
                    try:
                        segments = self._fallback_segmentation(video_path, output_dir)
                        results["segments"] = segments
                        logger.success(f"Fallback сегментация завершена: {len(segments)} сегментов")
                    except Exception as e:
                        logger.error(f"Ошибка fallback сегментации: {e}")
                        results["error"] = f"Ошибка fallback сегментации: {e}"
                        return results
            
            # 4. Постобработка сегментов (если есть)
            if (self.postprocessor and results["segments"] and 
                self.config.postprocessing.output_format != "16:9"):
                
                logger.info("Выполнение постобработки сегментов...")
                try:
                    # Конвертируем конфигурацию постобработки
                    from ..postprocessing import PostProcessingConfig as PPConfig
                    pp_config = PPConfig(
                        output_format=self.config.postprocessing.output_format,
                        blur_strength=self.config.postprocessing.blur_strength,
                        main_video_size=self.config.postprocessing.main_video_size,
                        video_quality=self.config.postprocessing.video_quality,
                        video_codec=self.config.postprocessing.video_codec
                    )
                    
                    # Извлекаем пути к файлам для постпроцессора
                    segment_paths = []
                    for segment in results["segments"]:
                        if isinstance(segment, dict):
                            segment_paths.append(segment["path"])
                        else:
                            segment_paths.append(segment)
                    
                    # Обрабатываем сегменты на месте (заменяем оригинальные)
                    processed_paths = self.postprocessor.process_segments(
                        segment_paths, 
                        pp_config
                    )
                    
                    # Обновляем информацию о сегментах с новыми путями
                    if processed_paths:
                        for i, new_path in enumerate(processed_paths):
                            if i < len(results["segments"]) and isinstance(results["segments"][i], dict):
                                results["segments"][i]["path"] = new_path
                                results["segments"][i]["filename"] = os.path.basename(new_path)
                            elif i < len(results["segments"]):
                                results["segments"][i] = new_path
                        
                        logger.success(f"Постобработка завершена: {len(processed_paths)} сегментов")
                    else:
                        logger.warning("Постобработка не создала сегменты")
                        
                except Exception as e:
                    logger.error(f"Ошибка постобработки: {e}")
                    results["error"] = f"Ошибка постобработки: {e}"
                    return results
            
            # 5. Сохранение результатов
            self._save_processing_results(results, output_dir)
            
            results["success"] = True
            logger.success(f"Обработка видео завершена: {video_path}")
            return results
            
        except Exception as e:
            logger.error(f"Ошибка обработки видео: {e}")
            results["error"] = str(e)
            return results
    
    def _save_processing_results(self, results: Dict, output_dir: str):
        """Сохранение результатов обработки в файлы."""
        try:
            import json
            
            # Сохраняем транскрипцию
            if results["transcription"]:
                transcription_file = os.path.join(output_dir, "transcription.json")
                with open(transcription_file, 'w', encoding='utf-8') as f:
                    json.dump(results["transcription"], f, indent=2, ensure_ascii=False)
                logger.info(f"Транскрипция сохранена: {transcription_file}")
            
            # Сохраняем анализ аудио
            if results["audio_analysis"]:
                audio_analysis_file = os.path.join(output_dir, "audio_analysis.json")
                with open(audio_analysis_file, 'w', encoding='utf-8') as f:
                    json.dump(results["audio_analysis"], f, indent=2, ensure_ascii=False)
                logger.info(f"Анализ аудио сохранен: {audio_analysis_file}")
            
            # Сохраняем информацию о сегментах
            if results["segments"]:
                segments_info = []
                for i, segment_data in enumerate(results["segments"]):
                    # Проверяем, является ли segment_data словарем или строкой
                    if isinstance(segment_data, dict):
                        # Новый формат с полной информацией
                        segment_info = segment_data.copy()
                    else:
                        # Старый формат - только путь к файлу
                        segment_info = {
                            "index": i + 1,
                            "path": segment_data,
                            "filename": os.path.basename(segment_data)
                        }
                        
                        # Добавляем тип сегмента на основе имени файла
                        if "smart_clip" in segment_data:
                            segment_info["type"] = "smart_segment"
                        elif "clip_" in segment_data:
                            segment_info["type"] = "scene_segment"
                    
                    segments_info.append(segment_info)
                
                segments_file = os.path.join(output_dir, "segments_info.json")
                with open(segments_file, 'w', encoding='utf-8') as f:
                    json.dump(segments_info, f, indent=2, ensure_ascii=False)
                logger.info(f"Информация о сегментах сохранена: {segments_file}")
            
            
        except Exception as e:
            logger.error(f"Ошибка сохранения результатов: {e}")
    
    def _fallback_segmentation(self, video_path: str, output_dir: str) -> List[str]:
        """
        Fallback сегментация с использованием только детекции сцен.
        Использует улучшенную логику из gui_pyqt.py для создания качественных клипов.
        
        Args:
            video_path: Путь к видео файлу
            output_dir: Директория для сохранения сегментов
            
        Returns:
            Список словарей с информацией о созданных сегментах
        """
        try:
            import subprocess
            from pathlib import Path
            from multiprocessing import Pool, cpu_count
            
            logger.info(f"Fallback сегментация: {video_path}")
            
            # Получаем информацию о видео
            script_dir = Path(__file__).parent.parent.parent
            ffprobe_path = script_dir / "ffprobe.exe"
            ffmpeg_path = script_dir / "ffmpeg.exe"
            
            # Получаем длительность видео
            cmd = [str(ffprobe_path), '-v', 'error', '-show_entries', 'format=duration',
                   '-of', 'default=noprint_wrappers=1:nokey=1', video_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                raise Exception(f"Не удалось получить длительность видео: {result.stderr}")
            
            total_duration = float(result.stdout.strip())
            logger.info(f"  Длительность: {total_duration:.2f} сек")
            
            # Получаем размер видео
            cmd = [str(ffprobe_path), '-v', 'error', '-select_streams', 'v:0',
                   '-show_entries', 'stream=width,height', '-of', 'csv=s=x:p=0', video_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                raise Exception(f"Не удалось получить размер видео: {result.stderr}")
            
            orig_width, orig_height = map(int, result.stdout.strip().split('x'))
            logger.info(f"  Разрешение: {orig_width}x{orig_height}")
            
            # Детекция сцен с обработкой ошибок PyTorch
            logger.info(f"  Детекция сцен (порог: {self.config.processing.scene_threshold})...")
            scene_ends = []
            
            try:
                # Пробуем использовать scenedetect
                from scenedetect import detect, ContentDetector
                scene_list = detect(video_path, ContentDetector(threshold=self.config.processing.scene_threshold))
                scene_ends = [scene[1].get_seconds() for scene in scene_list]
                logger.info(f"  Найдено сцен: {len(scene_list)}")
            except Exception as scene_error:
                logger.warning(f"Ошибка детекции сцен: {scene_error}")
                logger.info("Используем равномерное разделение видео")
                
                # Fallback: равномерное разделение на сегменты
                segment_duration = self.config.segmentation.max_length
                current_time = 0.0
                while current_time < total_duration:
                    scene_ends.append(min(current_time + segment_duration, total_duration))
                    current_time += segment_duration
                
                logger.info(f"  Создано равномерных сегментов: {len(scene_ends)}")
            
            # Создание клипов
            clips = self._create_fallback_clips(scene_ends, total_duration)
            logger.info(f"  Создано клипов: {len(clips)}")
            
            if not clips:
                logger.warning("Не удалось создать клипы")
                return []
            
            # Подготовка задач для параллельной обработки
            tasks = []
            for i, (start, end) in enumerate(clips):
                output_path = os.path.join(output_dir, f'clip_{i+1:03d}.mp4')
                tasks.append((video_path, start, end, output_path, orig_width, orig_height, self.config.segmentation.speed))
            
            # Параллельная обработка клипов
            logger.info(f"  Обработка клипов ({cpu_count()} процессов)...")
            created_segments = []
            
            with Pool(processes=cpu_count()) as pool:
                results = pool.map(self._cut_and_transform_clip, tasks)
                
                for i, success in enumerate(results):
                    if success:
                        start_time, end_time = clips[i]
                        segment_info = {
                            "path": tasks[i][3],  # output_path
                            "filename": os.path.basename(tasks[i][3]),
                            "start_time": start_time,
                            "end_time": end_time,
                            "duration": end_time - start_time,
                            "type": "scene_segment",
                            "index": i + 1
                        }
                        created_segments.append(segment_info)
                        logger.info(f"  Создан клип {i+1}/{len(tasks)}: {start_time:.1f}s-{end_time:.1f}s -> {tasks[i][3]}")
                    else:
                        logger.error(f"  Не удалось создать клип {i+1}: {tasks[i][3]}")
            
            logger.success(f"Fallback сегментация завершена: {len(created_segments)} сегментов")
            return created_segments
            
        except Exception as e:
            logger.error(f"Ошибка fallback сегментации: {e}")
            return []
    
    def _create_fallback_clips(self, scene_ends: List[float], total_duration: float) -> List[tuple]:
        """Создание клипов для fallback режима."""
        clips = []
        current_pos = 0.0
        
        while current_pos < total_duration:
            target_end = current_pos + self.config.segmentation.max_length
            candidates = [e for e in scene_ends if current_pos + self.config.segmentation.min_length <= e <= target_end]
            
            if candidates:
                clip_end = max(candidates)
            else:
                next_ends = [e for e in scene_ends if e > current_pos]
                if next_ends:
                    clip_end = min([e for e in next_ends if e > target_end] or [total_duration])
                else:
                    clip_end = total_duration
                
                if clip_end - current_pos < self.config.segmentation.min_length and clip_end < total_duration:
                    next_next = [e for e in scene_ends if e > clip_end]
                    if next_next:
                        clip_end = min(next_next)
            
            clips.append((current_pos, min(clip_end, total_duration)))
            current_pos = clip_end
        
        # Сортируем клипы по времени начала для хронологического порядка
        clips.sort(key=lambda x: x[0])
        return clips
    
    def _cut_and_transform_clip(self, args):
        """
        Обработка одного клипа с упрощенной логикой для надежности.
        """
        input_video, start_sec, end_sec, output_path, orig_width, orig_height, speed = args
        duration = end_sec - start_sec
        
        try:
            from pathlib import Path
            import subprocess
            
            script_dir = Path(__file__).parent.parent.parent
            ffmpeg_path = script_dir / "ffmpeg.exe"
            
            # Создаем директорию для выходного файла
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Упрощенная команда FFmpeg без сложных фильтров
            cmd = [
                str(ffmpeg_path), 
                '-ss', str(start_sec), 
                '-i', input_video, 
                '-t', str(duration),
                '-c:v', 'libx264',  # Используем надежный кодек
                '-c:a', 'aac',
                '-preset', 'fast',  # Быстрое кодирование
                '-crf', '23',       # Качество
                '-y',               # Перезаписать файл
                output_path
            ]
            
            # Добавляем изменение скорости если нужно
            if speed != 1.0:
                cmd.insert(-1, '-filter:a')
                cmd.insert(-1, f'atempo={speed}')
            
            logger.info(f"Обработка клипа: {start_sec:.2f}s - {end_sec:.2f}s -> {output_path}")
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                logger.error(f"Ошибка обработки клипа {output_path}: {result.stderr}")
                return False
            
            # Проверяем, что файл действительно создался
            if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                logger.error(f"Клип не создался или пустой: {output_path}")
                return False
            
            logger.success(f"Обработан клип: {output_path}")
            return True
            
        except subprocess.TimeoutExpired:
            logger.error(f"Timeout обработки клипа {output_path}")
            return False
        except Exception as e:
            logger.error(f"Ошибка обработки клипа {output_path}: {e}")
            return False
    
    def cleanup(self):
        """Очистка ресурсов."""
        try:
            if self.transcriber:
                self.transcriber.cleanup()
                logger.info("Ресурсы транскрибера очищены")
            
            if self.postprocessor:
                self.postprocessor.cleanup()
                logger.info("Ресурсы постпроцессора очищены")
            
            logger.info("Очистка ресурсов VideoProcessor завершена")
            
        except Exception as e:
            logger.error(f"Ошибка очистки ресурсов: {e}")
    
    def get_processing_stats(self, results: Dict) -> Dict:
        """
        Получение статистики обработки.
        
        Args:
            results: Результаты обработки
            
        Returns:
            Словарь со статистикой
        """
        stats = {
            "video_path": results.get("video_path", ""),
            "success": results.get("success", False),
            "transcription_segments": len(results.get("transcription", [])),
            "audio_analysis_duration": 0.0,
            "created_segments": len(results.get("segments", [])),
            "error": results.get("error")
        }
        
        # Длительность аудио
        audio_analysis = results.get("audio_analysis", {})
        if audio_analysis:
            audio_info = audio_analysis.get("audio_info", {})
            stats["audio_analysis_duration"] = audio_info.get("duration", 0.0)
        
        return stats
