#!/usr/bin/env python3
"""
emotion_socket_server.py - Простой сокет-сервер для передачи эмоций в TouchDesigner
"""

import socket
import json
import time
import threading
import signal
import sys
from muse_device import Muse2Device
from emotion_processor import EmotionProcessor
from config import EMOTION_LABELS

class EmotionSocketServer:
    """TCP сокет-сервер для передачи вектора эмоций"""

    def __init__(self, host='127.0.0.1', port=8765):
        self.host = host
        self.port = port
        self.server_socket = None
        self.client_socket = None
        self.client_address = None

        # Muse устройство и процессор эмоций
        self.muse = Muse2Device()
        self.emotion_processor = EmotionProcessor(self.muse)

        # Флаги управления
        self.is_running = False
        self.stop_flag = False
        self.muse_connected = False
        self.last_reconnect_attempt = 0
        self.reconnect_interval = 5  # Интервал попыток переподключения в секундах

        # Обработка Ctrl+C
        signal.signal(signal.SIGINT, self.signal_handler)

    def signal_handler(self, sig, frame):
        """Обработка Ctrl+C"""
        print("\n\n🛑 Остановка сервера...")
        self.stop_flag = True
        self.stop()
        sys.exit(0)

    def start(self):
        """Запуск сервера"""
        print(f"🚀 Запуск сервера на {self.host}:{self.port}")

        # Подключение к Muse (не блокирующее)
        self.connect_muse()

        if not self.muse_connected:
            print("⚠️ Muse 2 не подключен, сервер будет работать и пытаться переподключиться")
            print("📊 Будут отправляться нулевые значения эмоций")

        # Создание сокета
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(1)
            self.server_socket.settimeout(1.0)  # Для возможности прерывания

            self.is_running = True
            print(f"✅ Сервер запущен!")
            print(f"📡 Ожидание подключения TouchDesigner на порту {self.port}...")
            print(f"\nФормат данных: [angry, disgust, fear, happy, sad, surprise, neutral]")
            print("Сумма всех значений = 1.0\n")

            self.accept_connections()

        except Exception as e:
            print(f"❌ Ошибка запуска сервера: {e}")
            self.stop()

    def connect_muse(self):
        """Подключение к Muse 2"""
        if self.muse_connected:
            return True

        print("🔍 Подключение к Muse 2...")

        for attempt in range(3):
            if self.muse.connect():
                print("✅ Muse 2 подключен!")
                self.muse_connected = True
                self.last_reconnect_attempt = time.time()
                return True
            else:
                if attempt < 2:
                    print(f"⏱️ Попытка {attempt + 2}/3 через 2 секунды...")
                    time.sleep(2)

        self.muse_connected = False
        self.last_reconnect_attempt = time.time()
        return False

    def check_and_reconnect_muse(self):
        """Проверка соединения с Muse и попытка переподключения"""
        # Проверяем, подключен ли Muse
        if hasattr(self.muse, 'is_connected') and not self.muse.is_connected:
            self.muse_connected = False

        # Если не подключен и прошло достаточно времени с последней попытки
        if not self.muse_connected:
            current_time = time.time()
            if current_time - self.last_reconnect_attempt >= self.reconnect_interval:
                print("🔄 Попытка переподключения к Muse 2...")
                self.connect_muse()

    def accept_connections(self):
        """Принятие подключений клиентов"""
        while self.is_running and not self.stop_flag:
            try:
                # Ожидание подключения
                client_socket, client_address = self.server_socket.accept()

                # Закрываем предыдущее подключение если есть
                if self.client_socket:
                    self.client_socket.close()

                self.client_socket = client_socket
                self.client_address = client_address

                print(f"✅ TouchDesigner подключен: {client_address}")

                # Запуск потока отправки данных
                data_thread = threading.Thread(target=self.send_emotion_data)
                data_thread.daemon = True
                data_thread.start()

            except socket.timeout:
                continue
            except Exception as e:
                if self.is_running:
                    print(f"❌ Ошибка подключения: {e}")

    def send_emotion_data(self):
        """Отправка данных эмоций клиенту"""
        print(f"📤 Начата отправка данных...")

        while self.is_running and self.client_socket and not self.stop_flag:
            try:
                self.check_and_reconnect_muse()

                if self.muse_connected:
                    try:
                        emotion_vector = self.emotion_processor.get_emotion_vector()
                    except Exception as e:
                        print(f"⚠️ Ошибка получения данных от Muse: {e}")
                        self.muse_connected = False
                        emotion_vector = [0.0] * len(EMOTION_LABELS)
                else:
                    emotion_vector = [0.0] * len(EMOTION_LABELS)

                data = {
                    'emotions': emotion_vector,
                    'labels': EMOTION_LABELS,
                    'timestamp': time.time(),
                    'quality': self.muse.signal_quality if self.muse_connected else 0.0,
                    'is_worn': int(self.muse.is_worn) if self.muse_connected else 0,
                    'muse_connected': int(self.muse_connected)
                }

                str_data = '+'.join(map(str, emotion_vector + [data['quality'], data['is_worn'], data['muse_connected']]))
                self.client_socket.sendall(str_data.encode('utf-8'))

                # Вывод в консоль для отладки (каждые 10 отправок)
                if int(time.time() * 2) % 20 == 0:  # ~раз в 10 секунд
                    status = "✅" if self.muse_connected else "❌"
                    formatted_emotions = [f"{label}: {value:.3f}"
                                        for label, value in zip(EMOTION_LABELS, emotion_vector)]
                    print(f"📊 [{status} Muse] {' | '.join(formatted_emotions)}")

                # Задержка между отправками (30 FPS)
                time.sleep(1/30)

            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                print(f"⚠️ TouchDesigner отключен")
                self.client_socket = None
                break
            except Exception as e:
                import traceback
                print(f"❌ Ошибка отправки: {e}")
                traceback.print_exc()
                self.client_socket = None
                break

    def stop(self):
        """Остановка сервера"""
        self.is_running = False

        if self.client_socket:
            try:
                self.client_socket.close()
            except:
                pass

        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass

        if self.muse:
            self.muse.disconnect()

        print("✅ Сервер остановлен")


def main():
    """Точка входа"""
    import argparse

    parser = argparse.ArgumentParser(description='Emotion Socket Server')
    parser.add_argument('--host', default='127.0.0.1', help='IP адрес сервера (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8765, help='Порт сервера (default: 8765)')

    args = parser.parse_args()
    server = EmotionSocketServer(host=args.host, port=args.port)

    try:
        server.start()
    except KeyboardInterrupt:
        print("\n\nОстановка...")
        server.stop()
    except Exception as e:
        print(f"Критическая ошибка: {e}")
        server.stop()


if __name__ == "__main__":
    main()