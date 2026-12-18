"""
Smart Video Cutter - Главный файл приложения.
Умная нарезка видео с использованием транскрибации, анализа аудио и сегментации.
"""

import sys
import os
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.insert(0, str(Path(__file__).parent))

from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtCore import Qt

from modules.gui import MainWindow
from modules.core import Config


def setup_logging():
    """Настройка системы логирования."""
    logger.remove()
    
    # Консольный вывод
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    
    # Файловый вывод
    logger.add(
        "smart_video_cutter.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days"
    )


def check_dependencies():
    """Проверка зависимостей с fallback режимом."""
    try:
        from modules.core.module_loader import check_ai_dependencies, get_missing_dependencies
        
        ai_deps = check_ai_dependencies()
        missing_deps = get_missing_dependencies()
        
        if missing_deps:
            logger.warning(f"⚠️  Отсутствуют ИИ-зависимости: {', '.join(missing_deps)}")
            logger.info("🔄 Приложение будет работать в fallback режиме")
            return True  # Разрешаем запуск в fallback режиме
        else:
            logger.success("✅ Все зависимости доступны")
            return True
            
    except Exception as e:
        logger.error(f"Ошибка проверки зависимостей: {e}")
        logger.info("🔄 Приложение будет работать в fallback режиме")
        return True  # Разрешаем запуск даже при ошибке


def check_ffmpeg():
    """Проверка наличия FFmpeg."""
    script_dir = Path(__file__).parent
    ffmpeg_path = script_dir / "ffmpeg.exe"
    ffprobe_path = script_dir / "ffprobe.exe"
    
    if not ffmpeg_path.exists() or not ffprobe_path.exists():
        error_msg = f"""
❌ ОШИБКА: FFmpeg не найден!

Ожидаемые файлы:
- {ffmpeg_path}
- {ffprobe_path}

Для работы программы:
1. Скачайте FFmpeg с https://ffmpeg.org/download.html
2. Распакуйте архив
3. Скопируйте ffmpeg.exe, ffprobe.exe и ffplay.exe в папку с программой
        """
        logger.error(error_msg)
        return False
    
    return True


def main():
    """Главная функция приложения."""
    try:
        # Настройка логирования
        setup_logging()
        logger.info("Запуск Smart Video Cutter v3.0")
        logger.info("🎬 Новая функциональность: Постобработка видео с конвертацией формата и субтитрами!")
        
        # Проверка зависимостей (теперь всегда разрешает запуск)
        check_dependencies()
        
        # Проверка FFmpeg
        if not check_ffmpeg():
            QMessageBox.critical(
                None, 
                "FFmpeg не найден", 
                "FFmpeg не найден в папке программы. Проверьте лог для подробностей."
            )
            return 1
        
        # Создание приложения
        app = QApplication(sys.argv)
        app.setApplicationName("Smart Video Cutter")
        app.setApplicationVersion("3.0")
        app.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
        
        # Создание главного окна
        window = MainWindow()
        window.show()
        
        logger.info("Приложение запущено успешно")
        
        # Запуск главного цикла
        return app.exec_()
        
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        QMessageBox.critical(
            None, 
            "Критическая ошибка", 
            f"Произошла критическая ошибка: {e}"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
