from TeraTTS import TTS

from ruaccent import RUAccent
accentizer = RUAccent()
accentizer.load(omograph_model_size='turbo', use_dictionary=True)

MODEL_NAME = "TeraTTS/natasha-g2p-vits"
MODEL_NAME = "TeraTTS/glados-g2p-vits"
# Примечание: Вы можете найти все модели по адресу https://huggingface.co/TeraTTS, включая модель GLADOS
tts_instance = TTS(MODEL_NAME, add_time_to_end=2.0, preprocess_nums=True,
                   tokenizer_load_dict=True)


def voice(text):
    text = accentizer.process_all(text)
    print(f"Текст с ударениями и ё: {text}")
    audio = tts_instance(text, play=False, lenght_scale=1.2) * 0.9
    return audio
    # tts.save_wav(audio, "./test.wav")



# 'length_scale' можно использовать для замедления аудио для лучшего звучания (по умолчанию 1.1, указано здесь для примера)
# audio = tts(text)  # Создать аудио. Можно добавить ударения, используя '+'
# tts.play_audio(audio)  # Воспроизвести созданное аудио
# tts.save_wav(audio, "./test.wav")  # Сохранить аудио в файл


# Создать аудио и сразу его воспроизвести
if __name__ == '__main__':
    audio = voice(text="Привет, мир!")
    tts_instance.play_audio(audio)
