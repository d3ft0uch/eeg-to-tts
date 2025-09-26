"""
config.py - Конфигурация сервера и Muse 2
"""

import os
from enum import Enum

class Config:
    """Настройки сервера"""

    # Сервер
    HOST = os.getenv('SERVER_HOST', '0.0.0.0')
    PORT = int(os.getenv('SERVER_PORT', 5000))
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'

    # WebSocket настройки
    CORS_ALLOWED_ORIGINS = '*'
    PING_TIMEOUT = 60
    PING_INTERVAL = 25

    # Muse 2 настройки
    MUSE_MAC_ADDRESS = os.getenv('MUSE_MAC', None)  # Опционально для быстрого подключения
    MUSE_SERIAL_PORT = os.getenv('MUSE_PORT', None)  # COM порт для Windows

    # Параметры обработки
    SAMPLING_WINDOW = 3  # Секунды для анализа
    UPDATE_FREQUENCY = 2  # Обновлений в секунду
    SMOOTHING_BUFFER = 5  # Размер буфера сглаживания

    # Пороги качества сигнала
    MIN_SIGNAL_QUALITY = 0.3  # Минимальное качество для обработки
    SIGNAL_VARIANCE_THRESHOLD = 0.5  # Порог для определения "обруч не надет"
    MAX_SIGNAL_VARIANCE = 100  # Максимальная вариация (слишком много шума)

    # Параметры детекции артефактов моргания
    BLINK_THRESHOLD_RATIO = 3.0  # Отношение пика к среднему для детекции моргания
    BLINK_PEAK_FACTOR = 1.5  # Фактор для определения пиков относительно 95-го перцентиля

    # Emotion processing
    EMOTION_METHOD = 'softmax'  # 'softmax', 'normalized', 'square_normalized'
    TEMPERATURE = 1.0  # Для softmax

    # Reconnect настройки
    RECONNECT_ATTEMPTS = 5
    RECONNECT_DELAY = 5  # Секунды между попытками

class EmotionNames(Enum):
    """Порядок эмоций в векторе"""
    ANGRY = 0
    DISGUST = 1
    FEAR = 2
    HAPPY = 3
    SAD = 4
    SURPRISE = 5
    NEUTRAL = 6

# Экспорт
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
ZERO_VECTOR = [0.0] * 7