<h1 align="center">🎧 TTS Audiobooks</h1>  

<p align="center">
  <strong>Автоматизированный пайплайн создания аудиокниг из FB2/EPUB<br>
  с ASR-контролем качества и клонированием голоса на базе Qwen3-TTS</strong>
</p>  

<p align="center">
  <a href="#-быстрый-старт"><img src="https://img.shields.io/badge/🚀_Быстрый_старт-blue?style=for-the-badge" alt="Quick Start"></a>
  <a href="samples/"><img src="https://img.shields.io/badge/🎵_Демо_семплы-orange?style=for-the-badge" alt="Demo Samples"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/CUDA-12.4-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA">
</p>  

## ⚡ Установка

### Системные требования

| Компонент | Минимум | Рекомендовано | Примечание |
|-----------|---------|---------------|------------|
| GPU | NVIDIA ≥8 GB VRAM | NVIDIA ≥12 GB VRAM | CUDA 12.4+ |
| RAM | 16 GB | 32 GB | Для загрузки Qwen3-TTS + Ollama |
| Диск | 20 GB свободно | 50 GB+ | Модели + кэш + выходные файлы |
| Python | 3.10+ | 3.12 | 3.13 пока не поддерживается qwen-tts |
| FFmpeg | 7.x+ | 7.x+ | Обязателен для склейки MP3/M4B |
| Ollama | Запущенный сервис | Запущенный сервис | Модель `qwen2.5:7b` подтянется автоматически |

> ⚠️ **Без FFmpeg и запущенного Ollama пайплайн упадёт на этапе синтеза.**
  
  
  
## ⚙️ Конфигурация (`config.py`)

Все настройки вынесены в один файл. Откройте `config.py` в корне проекта и отредактируйте под свою книгу.

### Пути и формат вывода

| Переменная | По умолчанию | Описание |
|------------|-------------|----------|
| `INPUT_BOOK` | `"book.fb2"` | Путь к входной книге. Поддерживаются `.fb2`, `.epub`, `.txt` |
| `OUTPUT_DIR` | `"audiobook_output"` | Папка для готовых MP3-глав и финального M4B |
| `MAKE_M4B` | `True` | Собирать ли единый M4B с оглавлением и обложкой |
| `MAX_CHARS` | `350` | Макс. длина одного чанка для синтеза. **Не увеличивайте выше 500** — качество деградирует |

> 💡 `MAX_CHARS = 350` подобран эмпирически для Qwen3-TTS. При больших значениях модель начинает «глотать» окончания и терять интонацию. Если книга содержит длинные абзацы без знаков препинания, уменьшите до 250.

### Клонирование голоса

| Переменная | По умолчанию | Описание |
|------------|-------------|----------|
| `REF_AUDIO` | `"voice_sample.wav"` | Путь к эталонному аудио (5–15 сек) |
| `REF_TEXT` | *(см. ниже)* | **Точная** транскрипция того, что произносится в `REF_AUDIO` |

#### Требования к `REF_AUDIO`
- **Длительность:** 5–15 секунд (короче — недостаточно контекста, длиннее — шум накапливается)
- **Формат:** WAV, 16 kHz / 24 kHz, моно
- **Качество:** Чистая речь без музыки, эха, фонового шума и пауз
- **Содержание:** Желательно фраза с разнообразной фонетикой (не только гласные)

#### Зачем нужен `REF_TEXT`?
Qwen3-TTS использует пару `(аудио + текст)` для извлечения speaker embedding. Если текст не совпадает с реальным содержимым аудио, клонирование будет неточным: появятся артефакты, неверные ударения или чужой тембр. **Не оставляйте это поле пустым и не пишите «примерный» текст.**

### Нормализация русского текста

| Переменная | По умолчанию | Описание |
|------------|-------------|----------|
| `USE_LLM_NORMALIZER` | `True` | Склонять числа, даты, проценты через Ollama |
| `OLLAMA_MODEL` | `"qwen2.5:7b"` | Локальная модель для нормализации |
| `USE_ACCENTS` | `True` | Расставлять ударения и «ё» через RUAccent |

> ⚠️ **О trade-off скорости и качества:**
> - `USE_LLM_NORMALIZER = True` даёт корректное чтение «в 1995 г.» → «в тысяча девятьсот девяносто пятом году», но замедляет подготовку на ~2–5 сек/чанк.
> - Для художественной прозы без цифр можно безопасно отключить.
> - Для технической/документальной литературы — **обязательно включите**.
>
> `USE_ACCENTS = False` ускорит обработку в 3–5 раз, но модель будет сама угадывать ударения. Приемлемо только если `REF_AUDIO` уже содержит правильную просодию и текст простой.

### Пример минимальной конфигурации

Для быстрого теста с художественной книгой без цифр:

```python
INPUT_BOOK = "my_novel.fb2"
REF_AUDIO = "narrator_sample.wav"
REF_TEXT = "В тот вечер небо было особенно чистым и звёздным."

USE_LLM_NORMALIZER = False   # В прозе почти нет чисел
USE_ACCENTS = True           # Ударения важны для русского
MAX_CHARS = 350
MAKE_M4B = True  

```
### **Структура проекта**  
```
audiobook_maker/  
│  
├── config.py              # настройки  
├── text_prep.py           # парсинг FB2/EPUB/TXT, нормализация (Ollama), нарезка, ударения/ё  
├── quality.py             # словарь риска, ASR-сравнение, ASR-движок, audio_broken,  
│                          #   synthesize_checked, лог ревью  
├── tts_utils.py           # загрузка TTS-модели + слияние LoRA-адаптера  
├── audio_utils.py         # склейка WAV→MP3, сборка M4B, loudnorm  
├── main.py                # дирижёр  
│  
├── book.fb2               # входная книга (config.INPUT_BOOK)  
├── voice_sample.wav       # образец голоса (config.REF_AUDIO)  
├── risk_words.txt         # (опц.) доп. слова риска (config.RISK_WORDS_FILE)  
├── ru_stress_cf/          # (опц., путь B) адаптер для ручного слияния  
│   └── lora/  
│       ├── adapter.json  
│       └── adapter.safetensors  
│  
├── work_<hash>/           # создаётся автоматически: кэш «звучащего» результата  
│   ├── chunks/  
│   │   ├── ch001_part0000.wav  
│   │   ├── ch001_part0001.wav  
│   │   └── …  
│   ├── chapters_cache.json  
│   ├── cover.jpg          # обложка из книги (.jpg/.png/.gif/.webp — по magic bytes)  
│   └── review_log.jsonl   # куски, требующие прослушивания  
│  
└── audiobook_output/  
    └── <Название>_<hash6>_<enc4>/  
        ├── 001_Глава_1.mp3  
        ├── 002_Глава_2.mp3  
        ├── …  
        └── <Название>.m4b  
```  
## Установка ###

### Что и куда будет качаться (и как перехватить)

| Компонент | Куда лезет по умолчанию | Чем перехватить |
|---|---|---|
| Модели Qwen3-TTS (~4 ГБ) | `C:\Users\<ты>\.cache\huggingface` | `HF_HOME` [[14]] |
| faster-whisper (~1.5–3 ГБ) | тот же HF-кэш [[19]] | `HF_HOME` или `download_root` |
| Ollama + qwen2.5:7b (~5 ГБ) | `C:\Users\<ты>\.ollama\models` | `OLLAMA_MODELS` [[1]] |
| pip-кэш (~2–3 ГБ на torch) | `C:\Users\<ты>\AppData\Local\pip` | `PIP_CACHE_DIR` |
| RUAccent модели | папка внутри пакета ruaccent | ставим пакет/venv на D: |
| WAV/MP3/M4B книги | текущая папка запуска | запускаем с D: |

### Шаг 1. Папки на D:

Открой PowerShell и создай структуру:

```powershell
mkdir D:\AI
mkdir D:\AI\hf_cache
mkdir D:\AI\ollama_models
mkdir D:\AI\pip_cache
mkdir D:\AI\tmp
mkdir D:\TTS_Audiobooks
```

### Шаг 2. Переменные окружения (главный шаг)

PowerShell **от обычного пользователя** (не админ — переменные пользовательские):

```powershell
[Environment]::SetEnvironmentVariable("HF_HOME", "D:\AI\hf_cache", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "D:\AI\ollama_models", "User")
[Environment]::SetEnvironmentVariable("PIP_CACHE_DIR", "D:\AI\pip_cache", "User")
[Environment]::SetEnvironmentVariable("TMP", "D:\AI\tmp", "User")
[Environment]::SetEnvironmentVariable("TEMP", "D:\AI\tmp", "User")
```

`HF_HOME` перенаправляет весь кэш Hugging Face — и Qwen3-TTS, и faster-whisper, который качает модели именно туда [[11]]. `OLLAMA_MODELS` — официальная переменная Ollama для смены папки моделей [[1]]. `TMP/TEMP` важны: pip при установке torch распаковывает гигабайты во временную папку, и без этого C: может переполниться прямо во время установки.

**После этого закрой ВСЕ окна терминала и открой заново** — переменные подхватываются только новыми процессами. Если Ollama уже была установлена и висит в трее — выйди из неё полностью (иконка в трее → Quit) и запусти снова, иначе сервер продолжит писать в старую папку [[4]].

Проверка в новом окне:

```powershell
echo $env:HF_HOME
echo $env:OLLAMA_MODELS
```

Если уже что-то скачалось на C: — просто перенеси: содержимое `C:\Users\<ты>\.cache\huggingface` → `D:\AI\hf_cache`, а `C:\Users\<ты>\.ollama\models` → `D:\AI\ollama_models`, потом удали старые папки.

## Шаг 3. Python и venv на D:

Если Python ещё не стоит — при установке с python.org выбери «Customize installation» и путь `D:\Python312` (нужен Python 3.10+, лучше 3.11/3.12). Если уже стоит на C: — не страшно, сам интерпретатор весит ~100 МБ, тяжёлые пакеты уйдут в venv на D:.

```powershell
cd D:\TTS_Audiobooks
python -m venv D:\TTS_Audiobooks\.venv
D:\TTS_Audiobooks\.venv\Scripts\Activate.ps1
```

Если PowerShell ругается на политику выполнения:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Весь venv (включая torch ~3 ГБ и ruaccent с его моделями) будет лежать на D:.

### Шаг 4. PyTorch с CUDA и зависимости

В активированном venv:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy soundfile tqdm beautifulsoup4 lxml EbookLib ollama ruaccent faster-whisper safetensors
pip install qwen-tts
```

Для RTX 3080 подойдёт сборка cu121/cu124 — бери актуальную с pytorch.org. Проверка:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Должно вывести `True NVIDIA GeForce RTX 3080`.

### Шаг 5. FFmpeg на D:

Скачай сборку (например, с gyan.dev), распакуй в `D:\AI\ffmpeg` и добавь `D:\AI\ffmpeg\bin` в PATH пользователя:

```powershell
[Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path","User") + ";D:\AI\ffmpeg\bin", "User")
```

Новый терминал → `ffmpeg -version` должен работать.

### Шаг 6. Ollama

Установщик Ollama сам по себе небольшой, но если хочешь и программу на D: — у инсталлятора есть флаг:

```powershell
.\OllamaSetup.exe /DIR="D:\AI\Ollama"
```

Модели всё равно определяет `OLLAMA_MODELS`, так что даже установка по умолчанию + переменная = модели на D: [[1]]. После запуска (с новыми переменными!):

```powershell
ollama pull qwen2.5:7b
ollama list
```

Проверь, что `D:\AI\ollama_models\blobs` наполняется, а `C:\Users\<ты>\.ollama\models` — нет.

### Шаг 7. Проект и запуск

```powershell
cd D:\TTS_Audiobooks
git clone https://github.com/DimaTwanted/TTS_Audiobooks.git .
```

Положи сюда `book.fb2` и `voice_sample.wav`, поправь `config.py` (обязательно `REF_TEXT`!). Все рабочие папки — `work_<hash>/`, `audiobook_output/` — создаются **относительно текущей директории**, поэтому запускай всегда из `D:\TTS_Audiobooks`:

```powershell
cd D:\TTS_Audiobooks
.\.venv\Scripts\Activate.ps1
python main.py
```

При первом запуске модели Qwen3-TTS и Whisper скачаются в `D:\AI\hf_cache` — следи, что C: не растёт.

### Бонус: страховка прямо в коде

Чтобы проект не зависел от того, настроены ли переменные на конкретной машине, можно добавить в самое начало `main.py` (до импортов torch/quality):

```python
import os
os.environ.setdefault("HF_HOME", r"D:\AI\hf_cache")
```

`setdefault` не переопределит переменную, если она уже задана в системе. Но для Ollama это не сработает — сервер читает `OLLAMA_MODELS` при своём старте, а не из твоего процесса, так что переменная из шага 2 обязательна [[7]].

### Контрольный список

- [ ] `HF_HOME`, `OLLAMA_MODELS`, `PIP_CACHE_DIR`, `TMP/TEMP` заданы, терминалы перезапущены
- [ ] Ollama перезапущена из трея, `ollama pull` кладёт блобы на D:
- [ ] venv на D:, `torch.cuda.is_available() == True`
- [ ] ffmpeg в PATH
- [ ] запуск `python main.py` из `D:\TTS_Audiobooks`
- [ ] после первого куска проверить: `D:\AI\hf_cache` растёт, C: — нет

Единственное, что останется на C: — сам Python (~100 МБ, если не переустанавливал), Ollama-клиент (~сотни МБ, если без `/DIR`) и системные CUDA-библиотеки внутри torch уже в venv на D:.
