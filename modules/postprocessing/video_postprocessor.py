import os
import tempfile
import subprocess
import shutil
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
from loguru import logger

@dataclass
class PostProcessingConfig:
    output_format: str = "9:16"
    use_background: bool = True
    background_type: str = "original"  # "original", "video", "image"
    background_path: str = ""
    blur_strength: float = 30.0
    main_video_size: float = 0.8
    main_video_position: str = "center"
    video_quality: str = "high"
    video_codec: str = "libx264"

class VideoPostProcessor:
    def __init__(self, ffmpeg_path: Optional[str] = None):
        script_dir = Path(__file__).parent.parent.parent
        self.ffmpeg_path = Path(ffmpeg_path) if ffmpeg_path else script_dir / "ffmpeg.exe"
        self.ffprobe_path = script_dir / "ffprobe.exe"
        logger.info(f"Инициализация VideoPostProcessor, FFmpeg: {self.ffmpeg_path}")
    
    def _get_video_size(self, video_path: str) -> tuple:
        try:
            cmd = [str(self.ffprobe_path), '-v', 'error', '-select_streams', 'v:0',
                   '-show_entries', 'stream=width,height', '-of', 'csv=s=x:p=0', video_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                raise Exception(f"Не удалось получить размер видео: {result.stderr}")
            
            width, height = map(int, result.stdout.strip().split('x'))
            return width, height
        except Exception as e:
            logger.error(f"Ошибка получения размера видео {video_path}: {e}")
            return 1920, 1080

    def _create_format_filter(self, orig_width: int, orig_height: int, config: PostProcessingConfig, background_path: str = "") -> str:
        """Создание фильтра для форматирования видео с поддержкой различных типов фона."""
        
        # Определяем целевые размеры
        if config.output_format == "9:16":
            target_width = 1080
            target_height = 1920
        elif config.output_format == "1:1":
            target_width = target_height = 1080
        elif config.output_format == "16:9":
            target_width = 1920
            target_height = 1080
        else:
            # Если формат не требует изменения
            return ""
        
        # Если фон отключен, просто масштабируем и обрезаем
        if not config.use_background:
            scale_factor = max(target_width / orig_width, target_height / orig_height)
            scaled_width = int(orig_width * scale_factor)
            scaled_height = int(orig_height * scale_factor)
            crop_x = int((scaled_width - target_width) / 2)
            crop_y = int((scaled_height - target_height) / 2)
            
            return f"[0:v]scale={scaled_width}:{scaled_height},crop={target_width}:{target_height}:{crop_x}:{crop_y}[v]"
        
        # Создаем фон
        if config.background_type == "original":
            # Используем оригинальное видео как фон
            bg_filter = self._create_original_background_filter(orig_width, orig_height, target_width, target_height, config)
        elif config.background_type == "video" and background_path:
            # Используем пользовательское видео как фон
            bg_filter = self._create_video_background_filter(background_path, target_width, target_height, config)
        elif config.background_type == "image" and background_path:
            # Используем изображение как фон
            bg_filter = self._create_image_background_filter(background_path, target_width, target_height, config)
        else:
            # Fallback к оригинальному фону
            bg_filter = self._create_original_background_filter(orig_width, orig_height, target_width, target_height, config)
        
        # Создаем передний план (основное видео)
        fg_filter = self._create_foreground_filter(orig_width, orig_height, target_width, target_height, config)
        
        # Если фон отключен, просто используем основное видео
        if not config.use_background:
            return f"{fg_filter.replace('[fg]', '[v]')}"
        
        # Накладываем основное видео поверх фона по центру
        return f"{bg_filter};{fg_filter};[bg][fg]overlay=(W-w)/2:(H-h)/2[v]"
    
    def _create_original_background_filter(self, orig_width: int, orig_height: int, target_width: int, target_height: int, config: PostProcessingConfig) -> str:
        """Создание фильтра для оригинального фона."""
        scale_factor = max(target_width / orig_width, target_height / orig_height)
        scaled_width = int(orig_width * scale_factor)
        scaled_height = int(orig_height * scale_factor)
        crop_x = int((scaled_width - target_width) / 2)
        crop_y = int((scaled_height - target_height) / 2)
        
        blur_filter = f"boxblur=lr={config.blur_strength}:lp=1" if config.blur_strength > 0 else ""
        
        filter_parts = [
            f"[0:v]scale={scaled_width}:{scaled_height}",
            f"crop={target_width}:{target_height}:{crop_x}:{crop_y}"
        ]
        
        if blur_filter:
            filter_parts.append(blur_filter)
        
        return ",".join(filter_parts) + "[bg]"
    
    def _create_video_background_filter(self, video_path: str, target_width: int, target_height: int, config: PostProcessingConfig) -> str:
        """Создание фильтра для видео фона."""
        # Получаем размеры фонового видео
        bg_width, bg_height = self._get_video_size(video_path)
        
        # Масштабируем и обрезаем фоновое видео
        scale_factor = max(target_width / bg_width, target_height / bg_height)
        scaled_width = int(bg_width * scale_factor)
        scaled_height = int(bg_height * scale_factor)
        crop_x = int((scaled_width - target_width) / 2)
        crop_y = int((scaled_height - target_height) / 2)
        
        blur_filter = f"boxblur=lr={config.blur_strength}:lp=1" if config.blur_strength > 0 else ""
        
        filter_parts = [
            f"[1:v]scale={scaled_width}:{scaled_height}",
            f"crop={target_width}:{target_height}:{crop_x}:{crop_y}"
        ]
        
        if blur_filter:
            filter_parts.append(blur_filter)
        
        return ",".join(filter_parts) + "[bg]"
    
    def _create_image_background_filter(self, image_path: str, target_width: int, target_height: int, config: PostProcessingConfig) -> str:
        """Создание фильтра для изображения фона."""
        blur_filter = f"boxblur=lr={config.blur_strength}:lp=1" if config.blur_strength > 0 else ""
        
        filter_parts = [
            f"[1:v]scale={target_width}:{target_height}"
        ]
        
        if blur_filter:
            filter_parts.append(blur_filter)
        
        return ",".join(filter_parts) + "[bg]"
    
    def _create_foreground_filter(self, orig_width: int, orig_height: int, target_width: int, target_height: int, config: PostProcessingConfig) -> str:
        """Создание фильтра для переднего плана (основного видео)."""
        if config.output_format == "9:16":
            # Для вертикального формата: основное видео заполняет всю ширину, высота пропорциональна
            fg_width = target_width
            fg_height = int(target_width * orig_height / orig_width)
            
            # Если высота больше целевой, обрезаем
            if fg_height > target_height:
                fg_height = target_height
                fg_width = int(target_height * orig_width / orig_height)
        else:
            # Для других форматов заполняем весь экран
            fg_width = target_width
            fg_height = target_height
        
        # Масштабируем оригинальное видео
        scale_factor = max(fg_width / orig_width, fg_height / orig_height)
        scaled_width = int(orig_width * scale_factor)
        scaled_height = int(orig_height * scale_factor)
        
        # Обрезаем до нужного размера
        crop_x = int((scaled_width - fg_width) / 2)
        crop_y = int((scaled_height - fg_height) / 2)
        
        return f"[0:v]scale={scaled_width}:{scaled_height},crop={fg_width}:{fg_height}:{crop_x}:{crop_y}[fg]"

    def process_segments(self, segments: List[str], config: PostProcessingConfig) -> List[str]:
        logger.info(f"Начало постобработки {len(segments)} сегментов...")
        processed_segments = []
        
        for i, segment_path in enumerate(segments):
            logger.info(f"Обработка сегмента {i+1}/{len(segments)}: {segment_path}")
            if self.convert_and_replace(segment_path, config):
                processed_segments.append(segment_path)
            else:
                logger.error(f"Не удалось обработать сегмент: {segment_path}")
        
        logger.success(f"Постобработка завершена. Обработано {len(processed_segments)} сегментов.")
        return processed_segments

    def convert_and_replace(self, video_path: str, config: PostProcessingConfig) -> bool:
        orig_width, orig_height = self._get_video_size(video_path)
        
        # Подготавливаем входные файлы
        input_files = ['-i', video_path]
        
        # Добавляем дополнительный входной файл для пользовательского фона
        background_path = ""
        if config.use_background and config.background_type in ["video", "image"] and config.background_path:
            if config.background_type == "image":
                # Для изображения создаем временное видео
                background_path = self._create_video_from_image(config.background_path, video_path)
                if background_path:
                    input_files.extend(['-i', background_path])
            else:
                input_files.extend(['-i', config.background_path])
                background_path = config.background_path
        
        filter_complex = self._create_format_filter(orig_width, orig_height, config, background_path)
        
        if not filter_complex:
            return True

        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_output:
            temp_output_path = temp_output.name
        
        # Строим команду FFmpeg
        cmd = [str(self.ffmpeg_path)] + input_files + [
            '-filter_complex', filter_complex,
            '-map', '[v]',  # Используем выходной поток из фильтра
            '-map', '0:a',  # Берем аудио из оригинального видео
            '-c:v', config.video_codec, 
            '-c:a', 'aac',
            '-shortest',  # Останавливаем когда закончится самый короткий поток
            temp_output_path, '-y'
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                logger.error(f"Ошибка FFmpeg при обработке {video_path}: {result.stderr}")
                logger.error(f"Команда: {' '.join(cmd)}")
                os.remove(temp_output_path)
                return False

            shutil.move(temp_output_path, video_path)
            logger.success(f"Сегмент успешно обработан: {video_path}")
            return True

        except Exception as e:
            logger.error(f"Ошибка при обработке {video_path}: {e}")
            if os.path.exists(temp_output_path):
                os.remove(temp_output_path)
            return False
        finally:
            # Удаляем временное видео из изображения
            if background_path and config.background_type == "image" and os.path.exists(background_path):
                try:
                    os.remove(background_path)
                except:
                    pass
    
    def _create_video_from_image(self, image_path: str, reference_video: str) -> str:
        """Создание временного видео из изображения с длительностью как у референсного видео."""
        try:
            # Получаем длительность референсного видео
            cmd = [str(self.ffprobe_path), '-v', 'error', '-show_entries', 'format=duration',
                   '-of', 'default=noprint_wrappers=1:nokey=1', reference_video]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                logger.error(f"Не удалось получить длительность видео: {result.stderr}")
                return ""
            
            duration = float(result.stdout.strip())
            
            # Создаем временный файл для видео
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video:
                temp_video_path = temp_video.name
            
            # Создаем видео из изображения
            cmd = [
                str(self.ffmpeg_path), '-loop', '1', '-i', image_path,
                '-t', str(duration), '-pix_fmt', 'yuv420p',
                '-r', '30',  # 30 FPS
                temp_video_path, '-y'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode != 0:
                logger.error(f"Ошибка создания видео из изображения: {result.stderr}")
                os.remove(temp_video_path)
                return ""
            
            return temp_video_path
            
        except Exception as e:
            logger.error(f"Ошибка при создании видео из изображения: {e}")
            return ""

    def cleanup(self):
        pass
