"""Camada de integração com o servidor OpenAI-compatível que serve o Qwen3.5."""
from functools import lru_cache

from django.conf import settings
from openai import OpenAI

# Presets recomendados no model card do Qwen3.5-0.8B: (thinking, multimodal)
PRESETS = {
    (False, False): dict(temperature=1.0, top_p=1.0, top_k=20, min_p=0.0,
                         presence_penalty=2.0, repetition_penalty=1.0),
    (False, True): dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
                        presence_penalty=1.5, repetition_penalty=1.0),
    (True, False): dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                        presence_penalty=1.5, repetition_penalty=1.0),
    (True, True): dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                       presence_penalty=0.0, repetition_penalty=1.0),
}
OVERRIDABLE = ("temperature", "top_p", "top_k", "min_p",
               "presence_penalty", "repetition_penalty")


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    return OpenAI(
        base_url=settings.QWEN_BASE_URL,
        api_key=settings.QWEN_API_KEY,
        timeout=settings.QWEN_TIMEOUT,
    )


def build_messages(data: dict) -> list[dict]:
    if data.get("messages"):
        return [dict(m) for m in data["messages"]]

    messages = []
    if data.get("system"):
        messages.append({"role": "system", "content": data["system"]})

    parts = []
    if data.get("image_url"):
        parts.append({"type": "image_url", "image_url": {"url": data["image_url"]}})
    if data.get("video_url"):
        parts.append({"type": "video_url", "video_url": {"url": data["video_url"]}})
    if parts:
        parts.append({"type": "text", "text": data["prompt"]})
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": data["prompt"]})
    return messages


def is_multimodal(messages: list[dict]) -> bool:
    return any(
        isinstance(m["content"], list)
        and any(p.get("type") in ("image_url", "video_url") for p in m["content"])
        for m in messages
    )


def build_params(data: dict, messages: list[dict]) -> dict:
    thinking = data["enable_thinking"]
    sampling = dict(PRESETS[(thinking, is_multimodal(messages))])
    sampling.update({k: data[k] for k in OVERRIDABLE if k in data})

    return dict(
        model=settings.QWEN_MODEL,
        messages=messages,
        max_tokens=data["max_tokens"],
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        presence_penalty=sampling["presence_penalty"],
        extra_body={
            "top_k": sampling["top_k"],
            "min_p": sampling["min_p"],
            "repetition_penalty": sampling["repetition_penalty"],
            "chat_template_kwargs": {"enable_thinking": thinking},
        },
    )


def chat(params: dict):
    return get_client().chat.completions.create(**params)


def chat_stream(params: dict):
    return get_client().chat.completions.create(stream=True, **params)
