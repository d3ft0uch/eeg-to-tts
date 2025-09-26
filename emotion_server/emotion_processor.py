"""
emotion_processor.py - Обработка EEG и вычисление вектора эмоций
"""

import logging
from collections import deque

import numpy as np
from brainflow.data_filter import DataFilter, FilterTypes, WindowOperations
from scipy.special import softmax

from config import Config, EMOTION_LABELS, ZERO_VECTOR

logger = logging.getLogger(__name__)

class EmotionProcessor:
    """Процессор для вычисления вектора эмоций"""

    def __init__(self, muse_device):
        self.device = muse_device
        self.emotions = EMOTION_LABELS

        # Буферы для сглаживания
        self.vector_buffer = deque(maxlen=Config.SMOOTHING_BUFFER)

        # Параметры обработки
        self.method = Config.EMOTION_METHOD
        self.temperature = Config.TEMPERATURE

    def get_emotion_vector(self):
        """
        Получение вектора эмоций [7 значений, сумма = 1.0]

        Returns:
            list: [angry, disgust, fear, happy, sad, surprise, neutral]
                  или [0,0,0,0,0,0,0] если нет сигнала
        """

        # Проверка подключения
        if not self.device.is_connected:
            logger.debug("Устройство не подключено")
            return ZERO_VECTOR

        # Проверка качества сигнала
        quality, is_worn = self.device.check_signal_quality()
        print("QUALITY", quality, "IS_WORN", is_worn )
        if not is_worn:
            logger.debug("Обруч не надет")
            return ZERO_VECTOR

        if quality < Config.MIN_SIGNAL_QUALITY:
            logger.debug(f"Низкое качество сигнала: {quality:.1%}")
            return ZERO_VECTOR

        # Получаем данные
        data = self.device.get_current_data()

        if data is None:
            return ZERO_VECTOR

        try:
            # Извлечение признаков
            features = self._extract_features(data)

            if features is None:
                return ZERO_VECTOR

            # Вычисление scores для каждой эмоции
            scores = self._calculate_emotion_scores(features)
            # Преобразование в вероятности
            vector = self._scores_to_probabilities(scores)

            # Сглаживание
            smoothed_vector = self._smooth_vector(vector)

            # Конвертируем в список и гарантируем сумму = 1.0
            result = smoothed_vector.tolist()
            total = sum(result)
            if total > 0:
                result = [v / total for v in result]

            return result

        except Exception as e:
            logger.error(f"Ошибка обработки эмоций: {e}")
            return ZERO_VECTOR

    def _extract_features(self, data):
        """Извлечение признаков из EEG данных"""

        try:
            features = {}

            # BrainFlow ML метрики
            ml_metrics = self.device.get_ml_metrics(data)
            features.update(ml_metrics)

            # EEG данные
            eeg_channels = self.device.eeg_channels
            eeg_data = data[eeg_channels, :]

            # Предобработка
            processed_eeg = self._preprocess_eeg(eeg_data)

            # Спектральный анализ
            band_powers = self._extract_band_powers(processed_eeg)
            features.update(band_powers)

            # Асимметрии
            features['frontal_asymmetry'] = self._calculate_frontal_asymmetry(band_powers)
            features['temporal_asymmetry'] = self._calculate_temporal_asymmetry(band_powers)

            # Нормализованные мощности
            for band in ['theta', 'alpha', 'beta', 'gamma']:
                values = [band_powers.get(f'CH{i}_{band}', 0) for i in range(4)]
                features[f'{band}_power'] = np.mean(values)

            # Нормализация
            total_power = sum([features.get(f'{b}_power', 0)
                             for b in ['theta', 'alpha', 'beta', 'gamma']]) + 1e-6

            for band in ['theta', 'alpha', 'beta', 'gamma']:
                features[f'{band}_power'] /= total_power

            # Arousal и Valence
            features['arousal'] = (features.get('beta_power', 0) + features.get('gamma_power', 0)) / \
                                 (features.get('alpha_power', 0.5) + features.get('theta_power', 0.5) + 1e-6)
            features['valence'] = features.get('frontal_asymmetry', 0)

            return features

        except Exception as e:
            logger.error(f"Ошибка извлечения признаков: {e}")
            return None

    def _preprocess_eeg(self, eeg_data):
        """Предобработка EEG сигналов"""

        processed = np.copy(eeg_data)

        for i in range(processed.shape[0]):
            try:
                # Полосовой фильтр 1-50 Hz
                sampling_rate = self.device.sampling_rate if self.device.sampling_rate else 256
                DataFilter.perform_bandpass(
                    processed[i],
                    sampling_rate,
                    1.0, 50.0, 4,
                    FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
                    0
                )
            except Exception as e:
                logger.error(f"Ошибка фильтрации канала {i}: {e}")

        return processed

    def _extract_band_powers(self, eeg_data):
        """Извлечение мощностей частотных диапазонов"""

        band_powers = {}

        for i in range(eeg_data.shape[0]):
            try:
                # Проверяем, что у нас достаточно данных для PSD
                channel_data = eeg_data[i]
                sampling_rate = self.device.sampling_rate if self.device.sampling_rate else 256  # Default для Muse 2

                if len(channel_data) < sampling_rate:  # Минимум 1 секунда данных
                    logger.debug(f"Недостаточно данных для PSD канала {i}: {len(channel_data)} сэмплов")
                    for band in ['theta', 'alpha', 'beta', 'gamma']:
                        band_powers[f'CH{i}_{band}'] = 0.0
                    continue

                # PSD через Welch
                nfft = min(int(sampling_rate // 2), len(channel_data) // 2)
                overlap = nfft // 2

                psd = DataFilter.get_psd_welch(
                    channel_data,
                    nfft,
                    overlap,
                    sampling_rate,
                    WindowOperations.HAMMING.value
                )

                freqs = psd[1]
                powers = psd[0]

                # Частотные диапазоны
                band_powers[f'CH{i}_theta'] = np.mean(powers[(freqs >= 4) & (freqs < 8)])
                band_powers[f'CH{i}_alpha'] = np.mean(powers[(freqs >= 8) & (freqs < 13)])
                band_powers[f'CH{i}_beta'] = np.mean(powers[(freqs >= 13) & (freqs < 30)])
                band_powers[f'CH{i}_gamma'] = np.mean(powers[(freqs >= 30) & (freqs < 50)])

            except Exception as e:
                logger.error(f"Ошибка PSD для канала {i}: {e}")
                # Заполняем нулями
                for band in ['theta', 'alpha', 'beta', 'gamma']:
                    band_powers[f'CH{i}_{band}'] = 0.0

        return band_powers

    def _calculate_frontal_asymmetry(self, band_powers):
        """Фронтальная асимметрия (AF8 - AF7)"""
        # Каналы: TP9=0, AF7=1, AF8=2, TP10=3
        af7_alpha = band_powers.get('CH1_alpha', 0)
        af8_alpha = band_powers.get('CH2_alpha', 0)
        return (af8_alpha - af7_alpha) / (af8_alpha + af7_alpha + 1e-6)

    def _calculate_temporal_asymmetry(self, band_powers):
        """Височная асимметрия (TP10 - TP9)"""
        tp9_alpha = band_powers.get('CH0_alpha', 0)
        tp10_alpha = band_powers.get('CH3_alpha', 0)
        return (tp10_alpha - tp9_alpha) / (tp10_alpha + tp9_alpha + 1e-6)

    def _calculate_emotion_scores(self, features):
        """Вычисление scores для каждой эмоции"""

        scores = {}

        # Получаем значения признаков с дефолтными значениями
        conc = features.get('concentration', 0.5)
        relax = features.get('relaxation', 0.5)
        f_asym = features.get('frontal_asymmetry', 0)
        arousal = features.get('arousal', 0.5)
        alpha = features.get('alpha_power', 0.25)
        beta = features.get('beta_power', 0.25)
        gamma = features.get('gamma_power', 0.25)
        theta = features.get('theta_power', 0.25)

        # HAPPY
        scores['happy'] = (
            self._sigmoid(f_asym, 0.15, 10) * 3 +
            self._gaussian(conc, 0.6, 0.2) * 2 +
            self._gaussian(relax, 0.5, 0.2) * 1.5 +
            self._gaussian(arousal, 0.6, 0.3) * 1
        )

        # SAD
        scores['sad'] = (
            self._sigmoid(-f_asym, 0.15, 10) * 3 +
            self._gaussian(conc, 0.3, 0.2) * 2 +
            self._gaussian(relax, 0.7, 0.2) * 1.5 +
            self._gaussian(alpha, 0.45, 0.15) * 1 +
            self._gaussian(theta, 0.35, 0.15) * 1
        )

        # ANGRY
        scores['angry'] = (
            self._sigmoid(-f_asym, 0.0, 5) * 2 +
            self._gaussian(conc, 0.7, 0.2) * 2 +
            self._sigmoid(1 - relax, 0.7, 10) * 2 +
            self._sigmoid(beta, 0.4, 8) * 1.5 +
            self._sigmoid(arousal, 0.7, 5) * 2
        )

        # FEAR
        scores['fear'] = (
            self._sigmoid(-f_asym, 0.2, 10) * 3 +
            self._sigmoid(1 - relax, 0.8, 10) * 3 +
            self._sigmoid(arousal, 0.8, 5) * 2 +
            self._sigmoid(gamma, 0.35, 8) * 2
        )

        # SURPRISE
        scores['surprise'] = (
            self._sigmoid(conc, 0.7, 10) * 3 +
            self._gaussian(f_asym, 0.0, 0.15) * 2 +
            self._sigmoid(arousal, 0.75, 8) * 2 +
            self._sigmoid(gamma, 0.4, 10) * 3
        )

        # DISGUST
        scores['disgust'] = (
            self._sigmoid(-f_asym, 0.1, 5) * 2 +
            self._gaussian(conc, 0.5, 0.2) * 1.5 +
            self._gaussian(relax, 0.4, 0.2) * 1.5 +
            self._gaussian(arousal, 0.5, 0.3) * 1
        )

        # NEUTRAL
        scores['neutral'] = (
            self._gaussian(f_asym, 0.0, 0.1) * 3 +
            self._gaussian(conc, 0.5, 0.15) * 2 +
            self._gaussian(relax, 0.5, 0.15) * 2 +
            self._gaussian(arousal, 0.5, 0.2) * 2
        )

        return scores

    def _gaussian(self, value, center, sigma):
        """Гауссова функция схожести"""
        return np.exp(-((value - center) ** 2) / (2 * sigma ** 2))

    def _sigmoid(self, value, threshold, steepness=10):
        """Сигмоидная функция"""
        return 1 / (1 + np.exp(-steepness * (value - threshold)))

    def _scores_to_probabilities(self, scores):
        """Преобразование scores в вероятности"""

        # Создаем вектор в правильном порядке
        score_vector = np.array([scores.get(emotion, 0) for emotion in self.emotions])

        if self.method == 'softmax':
            probabilities = softmax(score_vector / self.temperature)
        elif self.method == 'normalized':
            score_vector = np.maximum(score_vector, 0)
            total = np.sum(score_vector) + 1e-6
            probabilities = score_vector / total
        else:  # square_normalized
            score_vector = np.maximum(score_vector, 0)
            score_vector = score_vector ** 2
            total = np.sum(score_vector) + 1e-6
            probabilities = score_vector / total

        return probabilities

    def _smooth_vector(self, vector):
        """Сглаживание вектора по времени"""

        # Убеждаемся, что vector - это 1D numpy array
        vector = np.asarray(vector).flatten()

        # Проверяем размерность
        if len(vector) != 7:
            logger.warning(f"Неверная размерность вектора: {len(vector)}, ожидалось 7")
            return vector

        self.vector_buffer.append(vector)

        if len(self.vector_buffer) == 1:
            return vector

        # Взвешенное среднее (новые значения важнее)
        vectors = np.array(list(self.vector_buffer))
        weights = np.exp(-np.arange(len(vectors))[::-1] * 0.3)
        weights = weights / weights.sum()

        # Правильное умножение: используем точечное произведение
        smooth_vector = np.zeros(7)
        for i in range(len(weights)):
            # Убеждаемся, что вектор одномерный перед умножением
            current_vector = np.asarray(vectors[i]).flatten()
            smooth_vector += current_vector * weights[i]

        # Нормализация
        smooth_vector = smooth_vector / (smooth_vector.sum() + 1e-6)

        return smooth_vector