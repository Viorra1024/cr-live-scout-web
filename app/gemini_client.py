from __future__ import annotations

import base64
import json
import re
import time
from typing import Any

import httpx

from .models import GeminiScanResult

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MODEL_CACHE_TTL_SEC = 15 * 60
FALLBACK_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
]
_EXCLUDED_TOKENS = (
    "embedding", "aqa", "imagen", "veo", "tts", "audio",
    "live", "robotics", "image-generation",
)
_VERSION_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)

OCR_PROMPT = (
    "Analyze this top-screen crop from a Clash Royale match or loading screen.\n"
    "Where to look:\n"
    "- Look in the TOP-LEFT corner, BELOW the iOS/Android system status bar (clock, battery, Dynamic Island) "
    'and BELOW any "Sharing screen" / screen-casting pill or bar.\n'
    "- Ignore all system status bar text.\n"
    "- The OPPONENT'S nickname is in the top-left of the Clash Royale HUD; its font may be colorful, metallic, "
    "or gradient (e.g., Pass Royale gold/rainbow gradient) with a dark outline.\n"
    "- The OPPONENT'S clan name is written in smaller WHITE text directly BELOW the opponent's nickname "
    "(ignore the small clan shield icon next to it).\n"
    "- Also extract the opponent's trophy count if visible.\n"
    "Return ONLY strict valid JSON matching this exact schema, without markdown fences or extra text:\n"
    '{"opponent_name": "", "clan_name": "", "opponent_trophies": null}\n'
    "Rules:\n"
    "- Preserve exact spelling, symbols, spaces, and capitalization of opponent_name and clan_name.\n"
    '- If clan name is missing or "No Clan", set "clan_name": "".\n'
    "- opponent_trophies must be an integer or null if not visible."
)


def model_priority_score(model_id: str) -> int:
    low = model_id.lower()
    score = 0
    m = _VERSION_RE.search(low)
    if m:
        major = int(m.group(1))
        minor = int(m.group(2)) if m.group(2) else 0
        score += major * 100 + minor * 10
    if "flash-lite" in low:
        score += 45
    elif "flash" in low:
        score += 30
    if "preview" not in low and "exp" not in low:
        score += 10
    if "latest" in low:
        score += 5
    return score


def parse_and_rank_models(data: dict[str, Any]) -> list[str]:
    models = data.get("models")
    if not isinstance(models, list):
        return []
    candidates: list[str] = []
    for obj in models:
        if not isinstance(obj, dict):
            continue
        raw_name = str(obj.get("name") or "")
        model_id = raw_name.removeprefix("models/").strip()
        if not model_id:
            continue
        methods = obj.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        low = model_id.lower()
        if "gemini" not in low or "flash" not in low:
            continue
        if any(tok in low for tok in _EXCLUDED_TOKENS):
            continue
        candidates.append(model_id)

    candidates.sort(key=lambda mid: (-model_priority_score(mid), len(mid)))
    return candidates


def extract_candidate_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    parts = content.get("parts") if isinstance(content.get("parts"), list) else []
    chunks = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")]
    return "".join(chunks).strip()


def parse_scan_json(raw_text: str, model_used: str) -> GeminiScanResult:
    cleaned = _FENCE_RE.sub("", raw_text).replace("```", "").strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(cleaned[start : end + 1])
        else:
            raise ValueError(f"Некорректный JSON от {model_used}: {raw_text[:260]}")

    if not isinstance(obj, dict):
        raise ValueError(f"Ожидался JSON-объект от {model_used}: {raw_text[:260]}")

    opponent_name = str(obj.get("opponent_name") or "").strip()
    clan_name = str(obj.get("clan_name") or "").strip()
    raw_trophies = obj.get("opponent_trophies")
    trophies = None
    if isinstance(raw_trophies, (int, float)):
        trophies = int(raw_trophies)
    elif isinstance(raw_trophies, str):
        digits = "".join(ch for ch in raw_trophies if ch.isdigit())
        trophies = int(digits) if digits else None

    return GeminiScanResult(
        opponent_name=opponent_name,
        clan_name=clan_name,
        opponent_trophies=trophies,
        model_used=model_used,
        raw_response=raw_text.strip(),
    )


class GeminiClient:
    def __init__(self, timeout: float = 20.0) -> None:
        self._timeout = timeout
        self._model_cache: dict[str, tuple[list[str], float]] = {}

    async def resolve_candidate_models(self, client: httpx.AsyncClient, api_key: str) -> list[str]:
        now = time.time()
        cached = self._model_cache.get(api_key)
        if cached and (now - cached[1]) < MODEL_CACHE_TTL_SEC:
            return cached[0]

        discovered: list[str] = []
        try:
            resp = await client.get(f"{GEMINI_BASE_URL}/models", params={"key": api_key})
            if resp.status_code == 200:
                discovered = parse_and_rank_models(resp.json())
        except Exception:
            discovered = []

        merged = list(dict.fromkeys(discovered + FALLBACK_MODELS))
        if discovered:
            self._model_cache[api_key] = (merged, now)
        return merged

    async def scan_top_bar(self, api_key: str, jpeg_bytes: bytes) -> GeminiScanResult:
        clean_key = api_key.strip()
        if not clean_key:
            raise ValueError("Не указан Gemini API Key")

        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": OCR_PROMPT},
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
            },
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            models = await self.resolve_candidate_models(client, clean_key)
            last_error: Exception = RuntimeError("Нет доступных моделей Gemini")

            for model in models:
                url = f"{GEMINI_BASE_URL}/models/{model}:generateContent"
                try:
                    resp = await client.post(url, params={"key": clean_key}, json=payload)
                except Exception as exc:
                    last_error = exc
                    continue

                if resp.status_code == 200:
                    data = resp.json()
                    text = extract_candidate_text(data)
                    if not text:
                        snippet = resp.text.replace("\n", " ")[:240]
                        last_error = RuntimeError(f"Gemini {model} HTTP 200 пустой текст: {snippet}")
                        continue
                    parsed = parse_scan_json(text, model)
                    if not parsed.opponent_name:
                        raise RuntimeError(
                            f"Модель {model} не нашла ник. Сырой ответ: {parsed.raw_response[:260]}"
                        )
                    return parsed

                err_msg = resp.text[:160]
                try:
                    err_msg = str(resp.json().get("error", {}).get("message") or err_msg)[:160]
                except Exception:
                    pass
                last_error = RuntimeError(f"Gemini {model} HTTP {resp.status_code}: {err_msg}")
                if resp.status_code in (401, 403):
                    raise last_error
                # 404/429/503/500/400 -> fall through to next model

            raise last_error
