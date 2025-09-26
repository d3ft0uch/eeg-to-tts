#!/usr/bin/env python3
import json
import os
import signal
import socket
import sys
import threading
import time
import openai
from openai import OpenAI
import pygame
import pygame.sndarray
from pythonosc import udp_client

from tera_tts import voice, tts_instance

SYSTEM_PROMPT = """Ты - голос медитативного оракула. Получаешь вектор эмоций [angry, disgust, fear, happy, sad, surprise, neutral] со значениями 0-1.

ЗАДАЧА: Дай ультракороткую медитативную инструкцию (30-40 секунд озвучки).

ФОРМАТ (только текст для озвучки):
[Признание эмоции]. 
[Действие с дыханием].
[Один простой образ].
[Финальная фраза-якорь].

Максимум 4 предложения. Простые слова. Прямые инструкции."""

class SimpleChatGPTTTSServer:
    def __init__(self,
                 host='127.0.0.1',
                 port=9997,
                 api_key='',
                 play_audio_locally=True,
                 osc_host='127.0.0.1',
                 osc_port=7000):
        self.timeout = 5 # SECONDS
        self.valid_time = None
        self.host = host
        self.port = port
        self.play_audio_locally = play_audio_locally

        self.osc_client = udp_client.SimpleUDPClient(osc_host, osc_port)
        self.osc_enabled = True
        print(f"📡 OSC client configured: {osc_host}:{osc_port}")

        # OpenAI setup
        if api_key:
            openai.api_key = api_key
        else:
            # Try to get from environment
            api_key = os.getenv('OPENAI_API_KEY')
            if api_key:
                openai.api_key = api_key
            else:
                print("⚠️ Warning: No OpenAI API key provided")

        # Pygame mixer for audio
        pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=1024)

        # Socket setup
        self.server_socket = None
        self.client_socket = None
        self.client_address = None

        # Control flags
        self.is_running = False
        self.stop_flag = False
        self.is_busy = False  # Global busy flag for background processing
        self.is_speaking = False  # Flag for TTS status
        self.prev_input = None

        # Message history for context
        self.conversation_history = []
        self.max_history = 10

        # Handle Ctrl+C
        signal.signal(signal.SIGINT, self.signal_handler)

    def signal_handler(self, sig, frame):
        """Handle Ctrl+C gracefully"""
        print("\n🛑 Stopping server...")
        self.stop_flag = True
        self.stop()
        sys.exit(0)

    def start(self):
        """Start the server"""
        print(f"🚀 Starting Simple ChatGPT+TTS server on {self.host}:{self.port}")

        # Create socket
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(1)
            self.server_socket.settimeout(1.0)

            self.is_running = True
            print("✅ Server started!")
            print(f"📡 Waiting for TouchDesigner connection on port {self.port}...")
            self.send_osc_status()
            self.accept_connections()

        except Exception as e:
            print(f"❌ Error starting server: {e}")
            self.stop()

    def accept_connections(self):
        """Accept client connections"""
        while self.is_running and not self.stop_flag:
            try:
                client_socket, client_address = self.server_socket.accept()

                # Close previous connection if exists
                if self.client_socket:
                    self.client_socket.close()

                self.client_socket = client_socket
                self.client_address = client_address

                print(f"✅ TouchDesigner connected: {client_address}")

                # Start handler thread
                handler_thread = threading.Thread(target=self.handle_client)
                handler_thread.daemon = True
                handler_thread.start()

            except socket.timeout:
                continue
            except Exception as e:
                if self.is_running:
                    print(f"❌ Connection error: {e}")

    def handle_client(self):
        """Handle client messages"""
        print("📤 Ready to receive messages...")
        buffer = ""

        while self.is_running and self.client_socket and not self.stop_flag:
            try:
                # Receive data
                data = self.client_socket.recv(4096).decode('utf-8')

                if not data:
                    print("⚠️ TouchDesigner disconnected")
                    break

                buffer += data

                # Process complete JSON messages (newline delimited)
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    if line.strip():
                        self.process_message(line.strip())

            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                print("⚠️ TouchDesigner disconnected")
                self.client_socket = None
                break
            except Exception as e:
                print(f"❌ Error handling client: {e}")
                self.client_socket = None
                break

    def process_message(self, message):
        """Process incoming text message"""
        try:
            # Parse JSON
            try:
                data = json.loads(message)
                text = data.get('text', '')
            except json.JSONDecodeError:
                # If JSON parsing fails, use raw message as text
                text = message

            if not text:
                print("⚠️ Empty text received")
                self.valid_time = None
                return

            print(f"\n📨 Received: {text[:100]}...")

            if self.prev_input == text:
                busy_response = "Дублирование запроса"
                self.send_response(busy_response, None)
                return
            self.prev_input = text
            # Check if system is busy
            if self.is_busy or self.is_speaking:
                # print("⚠️ System is busy, sending immediate response")
                busy_response = "Обрабатываю предыдущий запрос, подожди..."
                self.valid_time = None
                self.send_response(busy_response, None)
                return
            if sum(map(float, text.split(','))) < 0.3:
                r = "Не подключено"
                self.valid_time = None
                self.send_response(r, None)
                return
            # Send immediate acknowledgment
            if self.valid_time is None:
                self.valid_time = time.time()
                ack_response = "Продолжаю принимать значения..."
                self.send_response(ack_response, None)
            elif time.time() - self.valid_time >= self.timeout:
                ack_response = "Принято, обрабатываю..."
                self.send_response(ack_response, None)
                # Process in background
                bg_thread = threading.Thread(target=self._background_processing, args=(text,))
                bg_thread.daemon = True
                bg_thread.start()
            else:
                ack_response = "Продолжаю принимать значения..."
                self.send_response(ack_response, None)

        except json.JSONDecodeError:
            print(f"❌ Invalid JSON: {message}")
        except Exception as e:
            print(f"❌ Error processing message: {e}")

    def _background_processing(self, text):
        """Background processing for ChatGPT and TTS"""
        try:
            # Set busy flag
            self.is_busy = True
            self.is_speaking = False
            self.send_osc_status()  # Send OSC status
            # Get ChatGPT response
            gpt_response = self.get_chatgpt_response(text)

            if gpt_response:
                print(f"🤖 ChatGPT: {gpt_response[:100]}...")

                # Convert to speech
                audio_data = self.text_to_speech(gpt_response)

                if audio_data:
                    # Send response
                    self.send_response(gpt_response, audio_data)
                else:
                    # Send text only if TTS failed
                    self.send_response(gpt_response, None)

        except Exception as e:
            print(f"❌ Error in background processing: {e}")
        finally:
            # Clear busy flag
            self.is_busy = False
            self.is_speaking = False
            self.send_osc_status()  # Send OSC status

    def get_chatgpt_response(self, text):
        """Get response from ChatGPT"""
        try:
            messages = [
                           {"role": "system",
                            "content": SYSTEM_PROMPT}
                       ] + [{"role": "user", "content": text}]
            client = OpenAI(api_key=openai.api_key)

            response = client.chat.completions.create(
                model="gpt-5-mini",
                messages=messages,
            )

            gpt_text = response.choices[0].message.content
            return gpt_text

        except Exception as e:
            print(f"❌ ChatGPT API error: {e}")
            fallback = "Я не понимаю тебя"
            return fallback

    def text_to_speech(self, text):
        """Convert text to speech using Google TTS and return raw audio data"""
        try:
            audio = voice(text=text)
            self.is_speaking = True
            self.send_osc_status()
            tts_instance.play_audio(audio)
            return

        except Exception as e:
            print(f"❌ TTS error: {e}")
            return

    def send_osc_status(self):
        """Send speaking status via OSC to TouchDesigner"""
        if self.osc_enabled:
            try:
                # Send speaking state (0 or 1)
                self.osc_client.send_message("/tts/speaking", 1 if self.is_speaking else 0)
                # Send busy state
                self.osc_client.send_message("/tts/busy", 1 if self.is_busy else 0)
                print(f"📡 OSC: speaking={self.is_speaking}, busy={self.is_busy}")
            except Exception as e:
                print(f"⚠️ OSC send error: {e}")

    def send_response(self, text, audio_data):
        """Send response back to TouchDesigner"""
        try:
            # Send raw audio bytes directly
            if audio_data is not None:
                # Send audio size first (4 bytes)
                audio_size = len(audio_data)
                self.client_socket.sendall(audio_size.to_bytes(4, 'big'))

                # Send raw audio bytes
                self.client_socket.sendall(audio_data)

                print(f"🔊 Sent {audio_size} bytes of raw audio")
            else:
                # Send 0 size if no audio
                self.client_socket.sendall(text.encode('utf-8'))
                print("⚠️ No audio data to send")

            print("✅ Raw audio sent to TouchDesigner")

        except Exception as e:
            print(f"❌ Error sending response: {e}")

    def stop(self):
        """Stop the server"""
        self.is_running = False

        # Close connections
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

        # Quit pygame
        pygame.mixer.quit()

        print("✅ Server stopped")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Simple ChatGPT + TTS Server for TouchDesigner')
    parser.add_argument('--host', default='127.0.0.1', help='Server IP address')
    parser.add_argument('--port', type=int, default=9997, help='Server port')
    parser.add_argument('--api-key', help='OpenAI API key (or set OPENAI_API_KEY env var)', default='')
    parser.add_argument('--play-audio', action='store_true', help='Play audio locally on the server')
    parser.add_argument('--osc-host', default='127.0.0.1', help='OSC server address for TouchDesigner')
    parser.add_argument('--osc-port', type=int, default=7000, help='OSC port for TouchDesigner')

    args = parser.parse_args()


    # Check for API key
    if not args.api_key and not os.getenv('OPENAI_API_KEY'):
        print("⚠️ WARNING: No OpenAI API key provided!")
        print("Set it with --api-key or OPENAI_API_KEY environment variable")
        print("You can still test TTS functionality without ChatGPT")
        print()

    # Create and start server
    server = SimpleChatGPTTTSServer(host=args.host, port=args.port, api_key=args.api_key,
                                    play_audio_locally=True,
                                    osc_host=args.osc_host, osc_port=args.osc_port)

    try:
        server.start()
    except KeyboardInterrupt:
        print("\n\nStopping...")
        server.stop()
    except Exception as e:
        print(f"Critical error: {e}")
        server.stop()


if __name__ == "__main__":
    main()
