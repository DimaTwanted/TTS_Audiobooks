import os

import torch
from qwen_tts import Qwen3TTSModel

from . import config


def load_model():
    """Загружает TTS-модель (bf16, если GPU умеет; иначе fp16). Совместимо со старым torch_dtype."""
    print(f"Загрузка {config.TTS_MODEL_ID} на {config.TTS_DEVICE}...")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        return Qwen3TTSModel.from_pretrained(config.TTS_MODEL_ID, device_map=config.TTS_DEVICE, dtype=dtype)
    except TypeError:
        return Qwen3TTSModel.from_pretrained(config.TTS_MODEL_ID, device_map=config.TTS_DEVICE, torch_dtype=dtype)


def merge_stress_adapter(model, adapter_dir: str, beta: float = 1.0) -> int:
    """Вливает LoRA-адаптер ударений в веса модели в памяти. Считает на CPU, копирует обратно на GPU."""
    import json
    from safetensors import safe_open

    with open(os.path.join(adapter_dir, "adapter.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    scale = cfg["alpha"] / cfg["r"] * beta
    prefix = cfg["applied_to"]                      # "talker.model"
    params = dict(model.model.named_parameters())   # сверь атрибут .model с твоей версией qwen_tts
    merged = 0
    with safe_open(os.path.join(adapter_dir, "adapter.safetensors"), framework="pt") as src:
        modules = sorted({k[:-len(".lora_A.weight")] for k in src.keys() if k.endswith(".lora_A.weight")})
        for m in modules:
            matches = [n for n in params if n.endswith(f"{prefix}.{m}.weight")]
            if len(matches) != 1:
                raise RuntimeError(f"LoRA: для {m} найдено {len(matches)} параметров, ожидался 1")
            w = params[matches[0]]
            a = src.get_tensor(f"{m}.lora_A.weight").float()
            b = src.get_tensor(f"{m}.lora_B.weight").float()
            with torch.no_grad():
                upd = w.detach().float().cpu() + scale * (b @ a)
                w.copy_(upd.to(w.dtype).to(w.device))
            merged += 1
    return merged
