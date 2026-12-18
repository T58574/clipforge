"""
Модуль для ленивой загрузки зависимостей.
Позволяет работать без тяжелых ИИ-зависимостей.
"""

import importlib
from typing import Optional, Dict, Any
from loguru import logger


class ModuleLoader:
    """Класс для ленивой загрузки модулей с обработкой ошибок."""
    
    def __init__(self):
        self._modules: Dict[str, Any] = {}
        self._module_errors: Dict[str, str] = {}
    
    def load_module(self, module_name: str, package: Optional[str] = None) -> Optional[Any]:
        """
        Ленивая загрузка модуля с обработкой ошибок.
        
        Args:
            module_name: Имя модуля для загрузки
            package: Пакет, из которого загружать модуль
            
        Returns:
            Загруженный модуль или None при ошибке
        """
        try:
            if module_name in self._modules:
                return self._modules[module_name]
            
            if package:
                full_name = f"{package}.{module_name}"
            else:
                full_name = module_name
            
            module = importlib.import_module(full_name)
            self._modules[module_name] = module
            logger.success(f"Модуль {full_name} загружен успешно")
            return module
            
        except ImportError as e:
            error_msg = f"Не удалось загрузить модуль {module_name}: {e}"
            self._module_errors[module_name] = error_msg
            logger.warning(error_msg)
            return None
        except Exception as e:
            error_msg = f"Ошибка загрузки модуля {module_name}: {e}"
            self._module_errors[module_name] = error_msg
            logger.error(error_msg)
            return None
    
    def is_module_available(self, module_name: str) -> bool:
        """Проверка доступности модуля."""
        return module_name in self._modules and module_name not in self._module_errors
    
    def get_module_error(self, module_name: str) -> Optional[str]:
        """Получение ошибки загрузки модуля."""
        return self._module_errors.get(module_name)
    
    def get_available_modules(self) -> Dict[str, bool]:
        """Получение списка доступных модулей."""
        return {
            name: self.is_module_available(name) 
            for name in self._modules.keys()
        }


# Глобальный загрузчик модулей
module_loader = ModuleLoader()


def safe_import(module_name: str, package: Optional[str] = None) -> Optional[Any]:
    """
    Безопасный импорт модуля.
    
    Args:
        module_name: Имя модуля
        package: Пакет
        
    Returns:
        Модуль или None
    """
    return module_loader.load_module(module_name, package)


def check_ai_dependencies() -> Dict[str, bool]:
    """
    Проверка доступности ИИ-зависимостей.
    
    Returns:
        Словарь с результатами проверки
    """
    dependencies = {
        'whisper': safe_import('whisper'),
        'librosa': safe_import('librosa'),
        'numpy': safe_import('numpy'),
        'scipy': safe_import('scipy'),
        'soundfile': safe_import('soundfile')
    }
    
    return {name: module is not None for name, module in dependencies.items()}


def get_missing_dependencies() -> list:
    """Получение списка отсутствующих зависимостей."""
    available = check_ai_dependencies()
    return [name for name, is_available in available.items() if not is_available]
