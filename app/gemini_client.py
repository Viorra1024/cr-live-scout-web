from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import time
from typing import Any, Optional

import httpx

from .models import GeminiScanResult

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MODEL_CACHE_TTL_SEC = 15 * 60
OCR_CACHE_TTL_SEC = 60.0
MODEL_COOLDOWN_SEC = 5 * 60.0
PRIMARY_OCR_MODEL = "gemini-3.5-flash-lite"
PER_MODEL_TIMEOUT = httpx.Timeout(connect=4.0, read=8.0, write=5.0, pool=5.0)
DISCOVERY_TIMEOUT = httpx.Timeout(connect=3.0, read=4.0, write=4.0, pool=4.0)
FALLBACK_MODELS = [
    PRIMARY_OCR_MODEL,
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]
_EXCLUDED_TOKENS = (
    "embedding", "aqa", "imagen", "veo", "tts", "audio",
    "live", "robotics", "image-generation",
)
_VERSION_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
_ALLOWED_DETECTED_MODES = {"league", "ladder", "clan_war", "tournament", "challenge"}

OCR_PROMPT = (
    "Analyze this top-screen crop from a Clash Royale match or loading screen.\n"
    "Where to look:\n"
    "- Look in the TOP-LEFT corner, BELOW the iOS/Android system status bar (clock, battery, Dynamic Island, PiP) "
    'and BELOW any "Sharing screen" pill.\n'
    "- Ignore all system status bar text.\n"
    "- The OPPONENT'S nickname is in the top-left of the Clash Royale HUD; its font may be colorful, metallic, "
    "or gradient (Pass Royale gold/rainbow) with a dark outline.\n"
    "- The OPPONENT'S clan name is in smaller WHITE text directly BELOW the nickname (ignore the shield icon).\n"
    "- Extract trophies (Trophy Road) OR league_medals (Path of Legends / Ultimate Champion purple/gold medal rating) if visible.\n"
    '- Set "name_hidden": true ONLY if the game mode explicitly hides the opponent nickname (e.g. "???", "Opponent", "Противник").\n'
    '- Detect the match mode ("detected_mode") from visual cues (medals/league badge -> "league", trophy icon -> "ladder", '
    'duel crowns/colosseum/boat/clan war -> "clan_war", tournament icon -> "tournament", challenge/level-11 cap -> "challenge"). '
    'Use one of: "league", "ladder", "clan_war", "tournament", "challenge".\n'
    "Return ONLY strict valid JSON matching this exact schema, without markdown fences:\n"
    '{"opponent_name": "", "clan_name": "", "trophies": null, "league_medals": null, "name_hidden": false, "detected_mode": "clan_war"}\n'
    "Rules:\n"
    "- Preserve exact spelling, symbols, spaces, and capitalization of opponent_name and clan_name.\n"
    "- Обращай особое внимание на знаки препинания в конце ника: не путай нижнее подчёркивание '_' с точкой '.', тире '-' или запятой.\n"
    "- Даже если интерфейс игры на русском, но ник или клан похожи на латиницу (ASCII), НЕ возвращай кириллические двойники "
    "(А, В, С, Е, Н, К, М, О, Р, Т, Х, а, е, м, о, р, с, т, х, и вместо u). По умолчанию выбирай латиницу.\n"
    "- Even if the game UI is in Russian, when the clan or nickname looks like Latin ASCII (e.g. clan «RestoDelBarrio» -> "
    "nickname «Mamu», NOT Cyrillic «Мами»), default to Latin ASCII.\n"
    '- If clan name is missing or "No Clan", set "clan_name": "".\n'
    "- trophies and league_medals must be integers or null."
)


def model_priority_score(model_id: str) -> int:
    low = model_id.lower()
    score = 0
    if low == PRIMARY_OCR_MODEL:
        score += 2000
    elif low.startswith(f"{PRIMARY_OCR_MODEL}-"):
        score += 1900
    elif low == "gemini-3.7-flash":
        score += 1800
    elif low == "gemini-3.8-flash":
        score += 1700
    m = _VERSION_RE.search(low)
    if m:
        major = int(m.group(1))
        minor = int(m.group(2)) if m.group(2) else 0
        score += major * 100 + minor * 10
    if "flash-lite" in low:
        score += 200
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
        model_id = str(obj.get("name") or "").removeprefix("models/").strip()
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
    return "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")).strip()


def _opt_int(obj: dict[str, Any], *keys: str) -> Optional[int]:
    for k in keys:
        val = obj.get(k)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            return int(val)
        if isinstance(val, str):
            digits = "".join(ch for ch in val if ch.isdigit())
            if digits:
                return int(digits)
    return None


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
    trophies = _opt_int(obj, "trophies", "opponent_trophies")
    league_medals = _opt_int(obj, "league_medals")
    name_hidden = bool(obj.get("name_hidden", False)) or opponent_name == "???"

    raw_mode = str(obj.get("detected_mode") or "").strip().lower()
    detected_mode = raw_mode if raw_mode in _ALLOWED_DETECTED_MODES else None
    if detected_mode is None:
        if league_medals is not None:
            detected_mode = "league"
        elif trophies is not None:
            detected_mode = "ladder"

    return GeminiScanResult(
        opponent_name=opponent_name,
        clan_name=clan_name,
        trophies=trophies,
        league_medals=league_medals,
        name_hidden=name_hidden,
        detected_mode=detected_mode,
        model_used=model_used,
        raw_response=raw_text.strip(),
    )


class GeminiClient:
    def __init__(
        self,
        timeout: float | httpx.Timeout = PER_MODEL_TIMEOUT,
        cooldown_sec: float = MODEL_COOLDOWN_SEC,
    ) -> None:
        if isinstance(timeout, (int, float)):
            val = float(timeout)
            self._timeout = httpx.Timeout(connect=min(4.0, val), read=val, write=5.0, pool=5.0)
        else:
            self._timeout = timeout
        self._cooldown_sec = cooldown_sec
        self._model_cache: dict[str, tuple[list[str], float]] = {}
        self._ocr_cache: dict[str, tuple[GeminiScanResult, float]] = {}
        self._model_unavailable_until: dict[tuple[str, str], float] = {}

    def mark_model_unavailable(self, api_key: str, model: str, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else now
        self._model_unavailable_until[(api_key.strip(), model)] = ts + self._cooldown_sec

    def is_model_available(self, api_key: str, model: str, now: Optional[float] = None) -> bool:
        ts = time.time() if now is None else now
        key = (api_key.strip(), model)
        until = self._model_unavailable_until.get(key)
        if until is None:
            return True
        if ts >= until:
            self._model_unavailable_until.pop(key, None)
            return True
        return False

    async def resolve_candidate_models(self, client: httpx.AsyncClient, api_key: str) -> list[str]:
        now = time.time()
        cached = self._model_cache.get(api_key)
        if cached and (now - cached[1]) < MODEL_CACHE_TTL_SEC:
            return cached[0]

        discovered: list[str] = []
        try:
            resp = await client.get(
                f"{GEMINI_BASE_URL}/models",
                params={"key": api_key},
                timeout=DISCOVERY_TIMEOUT,
            )
            if resp.status_code == 200:
                discovered = parse_and_rank_models(resp.json())
        except Exception:
            discovered = []

        merged = list(dict.fromkeys(FALLBACK_MODELS + discovered))
        merged.sort(key=lambda mid: (-model_priority_score(mid), len(mid)))
        if discovered:
            self._model_cache[api_key] = (merged, now)
        return merged

    async def scan_top_bar(self, api_key: str, jpeg_bytes: bytes) -> GeminiScanResult:
        clean_key = api_key.strip()
        if not clean_key:
            raise ValueError("Не указан GEMINI_API_KEY")

        frame_hash = hashlib.sha256(jpeg_bytes).hexdigest()
        now = time.time()
        cached = self._ocr_cache.get(frame_hash)
        if cached and (now - cached[1]) <= OCR_CACHE_TTL_SEC:
            return cached[0]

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
            now_check = time.time()
            available = [m for m in models if self.is_model_available(clean_key, m, now_check)]
            candidates = available if available else models
            last_error: Exception = RuntimeError("Нет доступных моделей Gemini")
            failed_notes: list[str] = []

            for model in candidates[:4]:
                url = f"{GEMINI_BASE_URL}/models/{model}:generateContent"
                try:
                    resp = await client.post(
                        url,
                        params={"key": clean_key},
                        json=payload,
                        timeout=self._timeout,
                    )
                except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
                    self.mark_model_unavailable(clean_key, model)
                    failed_notes.append(f"{model}: таймаут")
                    last_error = RuntimeError(f"Gemini {model}: таймаут ({exc})")
                    continue
                except Exception as exc:
                    failed_notes.append(f"{model}: {type(exc).__name__}")
                    last_error = exc
                    continue

                if resp.status_code == 200:
                    text = extract_candidate_text(resp.json())
                    if not text:
                        failed_notes.append(f"{model}: пустой ответ")
                        last_error = RuntimeError(f"Gemini {model} HTTP 200 пустой текст")
                        continue
                    model_label = (
                        model
                        if not failed_notes
                        else f"{model} (после {', '.join(failed_notes)})"
                    )
                    parsed = parse_scan_json(text, model_label)
                    if not parsed.name_hidden and not parsed.opponent_name:
                        raise RuntimeError(
                            f"Модель {model_label} не нашла ник. Сырой ответ: {parsed.raw_response[:260]}"
                        )
                    self._ocr_cache[frame_hash] = (parsed, time.time())
                    return parsed

                err_msg = resp.text[:160]
                try:
                    err_msg = str(resp.json().get("error", {}).get("message") or err_msg)[:160]
                except Exception:
                    pass
                last_error = RuntimeError(f"Gemini {model} HTTP {resp.status_code}: {err_msg}")
                if resp.status_code in (401, 403):
                    raise last_error
                if resp.status_code in (429, 503):
                    self.mark_model_unavailable(clean_key, model)
                failed_notes.append(f"{model}: HTTP {resp.status_code}")

            if failed_notes:
                raise RuntimeError(f"Gemini OCR: {'; '.join(failed_notes)}") from last_error
            raise last_error
