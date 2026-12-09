# TTS_Audiobooks  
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
