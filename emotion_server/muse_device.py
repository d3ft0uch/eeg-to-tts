"""
muse_device.py - Управление подключением к Muse 2
"""

import logging
import threading
import time
from collections import deque

import numpy as np
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.ml_model import MLModel, BrainFlowMetrics, BrainFlowClassifiers, BrainFlowModelParams

from config import Config

logger = logging.getLogger(__name__)

class Muse2Device:
    """Класс для работы с Muse 2"""

    def __init__(self):
        self.board = None
        self.board_id = BoardIds.MUSE_2_BOARD.value
        self.params = BrainFlowInputParams()

        # Настройка параметров подключения
        if Config.MUSE_MAC_ADDRESS:
            self.params.mac_address = Config.MUSE_MAC_ADDRESS
        if Config.MUSE_SERIAL_PORT:
            self.params.serial_port = Config.MUSE_SERIAL_PORT

        # Состояние
        self.is_connected = False
        self.is_streaming = False
        self.signal_quality = 0.0
        self.is_worn = False  # Надет ли обруч

        # BrainFlow ML модели
        self.ml_models = {}
        self._init_ml_models()

        # Данные
        self.eeg_channels = None
        self.sampling_rate = None

        # Поток для переподключения
        self.reconnect_thread = None
        self.stop_reconnect = False

        # Буфер для проверки качества
        self.quality_buffer = deque(maxlen=10)

    def _init_ml_models(self):
        """Инициализация ML моделей BrainFlow"""
        try:
            # Mindfulness (концентрация)
            mindfulness_params = BrainFlowModelParams(
                BrainFlowMetrics.MINDFULNESS.value,
                BrainFlowClassifiers.DEFAULT_CLASSIFIER.value
            )
            self.ml_models['mindfulness'] = MLModel(mindfulness_params)

            # Restfulness (релаксация)
            restfulness_params = BrainFlowModelParams(
                BrainFlowMetrics.RESTFULNESS.value,
                BrainFlowClassifiers.DEFAULT_CLASSIFIER.value
            )
            self.ml_models['restfulness'] = MLModel(restfulness_params)

            logger.info("ML модели инициализированы")

        except Exception as e:
            logger.error(f"Ошибка инициализации ML моделей: {e}")

    def connect(self):
        """Подключение к Muse 2"""
        try:
            logger.info("Подключение к Muse 2...")

            # Создаем новый объект board
            self.board = BoardShim(self.board_id, self.params)

            # Подготовка сессии
            self.board.prepare_session()

            # Получаем информацию о каналах
            self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)
            self.sampling_rate = BoardShim.get_sampling_rate(self.board_id)

            # Запуск потока данных
            self.board.start_stream(45000)

            # Подготовка ML моделей
            for model in self.ml_models.values():
                model.prepare()

            self.is_connected = True
            self.is_streaming = True

            logger.info(f"✅ Подключено! Каналы: {self.eeg_channels}, Частота: {self.sampling_rate} Hz")

            # Даем время на стабилизацию
            time.sleep(2)

            # Проверка начального качества
            self._check_initial_quality()

            return True

        except Exception as e:
            logger.error(f"❌ Ошибка подключения: {e}")
            self.is_connected = False
            return False

    def disconnect(self):
        """Отключение от Muse 2"""
        try:
            self.stop_reconnect = True

            if self.board and self.is_connected:
                logger.info("Отключение от Muse 2...")

                if self.is_streaming:
                    self.board.stop_stream()
                    self.is_streaming = False

                self.board.release_session()
                self.is_connected = False

                # Освобождение ML моделей
                for model in self.ml_models.values():
                    try:
                        model.release()
                    except:
                        pass

                logger.info("✅ Отключено")

        except Exception as e:
            logger.error(f"Ошибка при отключении: {e}")

    def get_current_data(self, duration=None):
        """
        Получение текущих данных

        Returns:
            np.array или None если нет подключения
        """
        if not self.is_connected or not self.board:
            return None

        try:
            if duration is None:
                duration = Config.SAMPLING_WINDOW

            num_samples = int(self.sampling_rate * duration)
            data = self.board.get_current_board_data(num_samples)

            if data.shape[1] < num_samples / 2:
                return None

            return data

        except Exception as e:
            logger.error(f"Ошибка получения данных: {e}")
            self._handle_connection_error()
            return None

    def check_signal_quality(self):
        """
        Проверка качества сигнала и определение надет ли обруч

        Returns:
            tuple: (quality: float, is_worn: bool)
        """
        if not self.is_connected:
            return 0.0, False

        data = self.get_current_data(duration=1)

        if data is None:
            return 0.0, False

        try:
            eeg_data = data[self.eeg_channels, :]

            # Анализ каждого канала
            channel_qualities = []
            variances = []
            blink_indicators = []

            for i in range(len(self.eeg_channels)):
                channel_data = eeg_data[i]

                # Вариация сигнала
                variance = np.var(channel_data)
                variances.append(variance)

                # Стандартное отклонение
                std = np.std(channel_data)

                # Детекция артефактов моргания
                # Моргание создаёт характерные пики в лобных каналах
                is_blink_artifact = False
                if i < 2:  # Первые каналы обычно лобные у Muse
                    # Анализ амплитуды
                    max_amplitude = np.max(np.abs(channel_data))
                    mean_amplitude = np.mean(np.abs(channel_data))

                    # Подсчёт пиков
                    percentile_95 = np.percentile(np.abs(channel_data), 95)
                    peaks_count = np.sum(np.abs(channel_data) > percentile_95 * Config.BLINK_PEAK_FACTOR)

                    # Если есть высокие пики относительно среднего - вероятно моргание
                    if (max_amplitude > mean_amplitude * Config.BLINK_THRESHOLD_RATIO and
                        peaks_count < len(channel_data) * 0.1):  # Пики не более 10% времени
                        is_blink_artifact = True
                        blink_indicators.append(True)
                    else:
                        blink_indicators.append(False)
                else:
                    blink_indicators.append(False)

                # Оценка качества канала с учётом артефактов
                if variance < Config.SIGNAL_VARIANCE_THRESHOLD:
                    # Слишком низкая вариация - обруч не надет или плохой контакт
                    quality = 0.0
                elif std > Config.MAX_SIGNAL_VARIANCE and not is_blink_artifact:
                    # Слишком много шума (но не моргание)
                    quality = 0.2
                elif is_blink_artifact:
                    # При моргании считаем качество приемлемым
                    quality = 0.7
                elif 0.5 < std < 50:
                    # Нормальный сигнал
                    quality = 1.0
                else:
                    # Промежуточное качество
                    quality = 0.5

                channel_qualities.append(quality)

            # Общая оценка качества
            overall_quality = np.mean(channel_qualities)

            # Проверка: все ли каналы имеют одинаковую низкую вариацию
            variance_std = np.std(variances)
            all_channels_similar = variance_std < 0.1 and np.mean(variances) < Config.SIGNAL_VARIANCE_THRESHOLD

            # Если обнаружены артефакты моргания, это признак того, что обруч надет
            has_blink_artifacts = any(blink_indicators)

            # Обруч надет если:
            # 1. Качество выше минимального порога ИЛИ обнаружены артефакты моргания
            # 2. Каналы не показывают одинаковые значения
            is_worn = (overall_quality > Config.MIN_SIGNAL_QUALITY or has_blink_artifacts) and not all_channels_similar

            # Сглаживание через буфер
            self.quality_buffer.append(overall_quality)
            smoothed_quality = np.mean(self.quality_buffer)

            self.signal_quality = smoothed_quality
            self.is_worn = is_worn

            return smoothed_quality, is_worn

        except Exception as e:
            logger.error(f"Ошибка проверки качества: {e}")
            return 0.0, False

    def _check_initial_quality(self):
        """Начальная проверка качества после подключения"""
        logger.info("Проверка качества сигнала...")

        quality, is_worn = self.check_signal_quality()

        if not is_worn:
            logger.warning("⚠️ Обруч не надет или плохой контакт!")
        elif quality < Config.MIN_SIGNAL_QUALITY:
            logger.warning(f"⚠️ Низкое качество сигнала: {quality:.1%}")
        else:
            logger.info(f"✅ Качество сигнала: {quality:.1%}")

    def _handle_connection_error(self):
        """Обработка ошибки подключения"""
        logger.warning("Обнаружена проблема с подключением")
        self.is_connected = False

        # Запуск потока переподключения
        if not self.reconnect_thread or not self.reconnect_thread.is_alive():
            self.stop_reconnect = False
            self.reconnect_thread = threading.Thread(target=self._reconnect_loop)
            self.reconnect_thread.daemon = True
            self.reconnect_thread.start()

    def _reconnect_loop(self):
        """Цикл переподключения"""
        logger.info("Запуск цикла переподключения...")

        attempts = 0
        while attempts < Config.RECONNECT_ATTEMPTS and not self.stop_reconnect:
            attempts += 1
            logger.info(f"Попытка переподключения {attempts}/{Config.RECONNECT_ATTEMPTS}")

            # Отключаемся полностью
            try:
                if self.board:
                    self.board.release_session()
            except:
                pass

            # Ждем
            time.sleep(Config.RECONNECT_DELAY)

            # Пытаемся подключиться
            if self.connect():
                logger.info("✅ Успешное переподключение!")
                break
        else:
            logger.error("❌ Не удалось переподключиться")

    def get_ml_metrics(self, data):
        """Получение метрик от BrainFlow ML моделей"""
        if data is None or data.size == 0:
            return {}

        metrics = {}

        try:
            if 'mindfulness' in self.ml_models:
                metrics['concentration'] = self.ml_models['mindfulness'].predict(data)
            if 'restfulness' in self.ml_models:
                metrics['relaxation'] = self.ml_models['restfulness'].predict(data)
        except Exception as e:
            logger.error(f"Ошибка ML предсказания: {e}")

        return metrics