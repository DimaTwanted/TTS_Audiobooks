# ================= НАСТРОЙКИ =================
INPUT_BOOK = "Test.txt"              # .fb2, .epub, .txt
OUTPUT_DIR = "audiobook_output"      # корневая папка; каждая книга создает свою подпапку
MAKE_M4B = True
MAX_CHARS = 350                      # жёсткий лимит длины куска озвучки

# Клонирование голоса
REF_AUDIO = "voice_sample.wav"       # ~4–8 с чистой речи: короче эталон = меньше обрывов с адаптером
REF_TEXT = "Сегодня я записываю короткий образец своего голоса, чтобы проверить, насколько точно нейросеть передаст интонацию."  # ОБЯЗАТЕЛЬНО замени!

# Нормализация текста
USE_LLM_NORMALIZER = True
OLLAMA_MODEL = "qwen2.5:7b"
OLLAMA_NUM_CTX = 4096

# Ударения / ё
USE_STRESS = True                    # знаки U+0301 (требует модель/адаптер с поддержкой ударений!)
USE_YO = True                        # ёфикация, если USE_STRESS=False
RUACCENT_MODEL = "turbo3.1"          # сверь с установленной версией ruaccent

# Qwen3-TTS
# Путь A (рекомендую): готовая слитая модель с адаптером ударений — drop-in замена Base.
TTS_MODEL_ID = "siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf"
# Путь B: чистая Base + влить LoRA вручную (закомментируй строку выше, раскомментируй ниже):
# TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
STRESS_ADAPTER_DIR = ""              # напр. "ru_stress_cf/lora"; "" = не вливать
STRESS_LORA_BETA = 1.0               # 1.0 полный адаптер; 0.35 — экспериментально против обрывов
TTS_LANGUAGE = "Russian"             # сверь с README пакета (возможно "ru")
TTS_DEVICE = "cuda:0"
TTS_TEMPERATURE = 0.5                # было 0.65
TTS_TOP_P = 0.85                     # было 0.9
TTS_BASE_SEED = 1000                 # дубль N = seed + N

# ASR-проверка (faster-whisper)
USE_ASR_CHECK = True
ASR_MODEL = "large-v3"         # "small"/"medium" — быстрее, но грубее
ASR_DEVICE = "cpu"                   # "cuda" только если есть свободная VRAM
ASR_COMPUTE = "int8"
ASR_THRESHOLD = 0.85                 # порог пословного совпадения (0..1)
ASR_MAX_TRIES = 5                    # было 3
#RISK_WORDS_FILE = "configs/risk_words.txt"   # доп. слова риска, по одному на строку (необязательно)

# Громкость (EBU R128)
NORMALIZE_LOUDNESS = True
LOUDNORM_I = -18.0
LOUDNORM_TP = -3.0
LOUDNORM_LRA = 9.0
HIGHPASS_HZ = 65                     # 0 = не срезать низ

# Кодирование
MP3_BITRATE = "128k"
M4B_BITRATE = "128k"
CLEANUP_WAVS = False                 # удалить WAV-чанки после успешной сборки
