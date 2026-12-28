from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from .gemini_client import GeminiClient
from .image_processor import crop_and_encode_header
from .models import DeckDuelStatus, GameMode, RoomConfigUpdate
from .room_store import RoomStore, sanitize_room_id
from .supercell_client import SupercellClient

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="CR Live Scout Web Companion", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = RoomStore()
gemini_client = GeminiClient()
supercell_client = SupercellClient()


class StatusUpdateBody(BaseModel):
    status: DeckDuelStatus


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/room/{room_id}", response_class=HTMLResponse)
async def room_page(room_id: str) -> FileResponse:
    # Ensure room exists on first visit
    store.get_or_create(room_id)
    return FileResponse(STATIC_DIR / "room.html")


@app.get("/api/rooms/{room_id}")
async def get_room(room_id: str) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    return room.to_public().model_dump()


@app.get("/api/rooms/{room_id}/events")
async def room_events(room_id: str, request: Request) -> StreamingResponse:
    room = store.get_or_create(room_id)
    queue = store.subscribe(room)

    async def event_stream():
        try:
            # Send initial snapshot immediately
            yield f"data: {room.to_public().model_dump_json()}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"data: {payload}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            store.unsubscribe(room, queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/rooms/{room_id}/config")
async def update_room_config(room_id: str, body: RoomConfigUpdate) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    public = store.update_config(room, body)
    # Auto-fetch my decks if player_tag and supercell token are available and my_decks empty
    if room.player_tag and room.effective_supercell_token() and not room.my_decks:
        try:
            profile, decks = await supercell_client.fetch_player_with_decks(
                room.effective_base_url(),
                room.effective_supercell_token(),
                room.player_tag,
                room.game_mode,
            )
            public = store.apply_my_decks(room, profile, decks)
        except Exception as exc:
            room.error_message = f"Не удалось загрузить ваш профиль: {exc}"
            public = store.publish(room)
    return public.model_dump()


@app.post("/api/rooms/{room_id}/my-profile/refresh")
async def refresh_my_profile(room_id: str) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    token = room.effective_supercell_token()
    if not token or not room.player_tag:
        raise HTTPException(status_code=400, detail="Укажите ваш тег игрока и Supercell API Token")
    try:
        profile, decks = await supercell_client.fetch_player_with_decks(
            room.effective_base_url(), token, room.player_tag, room.game_mode
        )
        room.error_message = None
        room.status_message = f"Ваши колоды обновлены ({len(decks)} шт.)"
        return store.apply_my_decks(room, profile, decks).model_dump()
    except Exception as exc:
        room.error_message = str(exc)
        store.publish(room)
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/rooms/{room_id}/decks/{side}/{deck_index}/status")
async def update_deck_status(
    room_id: str, side: str, deck_index: int, body: StatusUpdateBody
) -> dict[str, Any]:
    if side not in ("my", "enemy"):
        raise HTTPException(status_code=400, detail="side must be 'my' or 'enemy'")
    room = store.get_or_create(room_id)
    return store.set_deck_status(room, side, deck_index, body.status).model_dump()


@app.post("/api/rooms/{room_id}/reset-duel")
async def reset_duel(room_id: str) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    return store.reset_duel(room).model_dump()


@app.post("/api/rooms/{room_id}/clear")
async def clear_room(room_id: str) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    return store.clear_enemy(room).model_dump()


async def _extract_image_and_overrides(request: Request) -> tuple[bytes, dict[str, Optional[str]]]:
    """
    Accepts screenshots in 3 convenient formats so iPhone Shortcuts & browsers both work effortlessly:
    1. multipart/form-data (`file` or `image` field)
    2. Raw image bytes (`image/png`, `image/jpeg`, `image/heic`, `application/octet-stream`)
    3. JSON body `{"image_base64": "..."}`
    """
    content_type = (request.headers.get("content-type") or "").lower()
    overrides: dict[str, Optional[str]] = {}

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file") or form.get("image") or form.get("screenshot")
        if upload is None:
            # Fallback: pick first file-like field
            for _, val in form.multi_items():
                if hasattr(val, "read"):
                    upload = val
                    break
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Файл скриншота не найден в multipart-запросе")
        img_bytes = await upload.read()
        for key in ("room", "mode", "player_tag", "supercell_token", "gemini_api_key", "supercell_base_url"):
            val = form.get(key)
            if isinstance(val, str) and val.strip():
                overrides[key] = val.strip()
        return img_bytes, overrides

    if "application/json" in content_type:
        data = await request.json()
        b64 = str(data.get("image_base64") or data.get("image") or "").strip()
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        if not b64:
            raise HTTPException(status_code=400, detail="Поле image_base64 пустое")
        img_bytes = base64.b64decode(b64)
        for key in ("room", "mode", "player_tag", "supercell_token", "gemini_api_key", "supercell_base_url"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                overrides[key] = val.strip()
        return img_bytes, overrides

    # Raw binary upload (e.g. iOS Shortcuts "Request Body: File")
    img_bytes = await request.body()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Пустое тело запроса — передайте скриншот")
    return img_bytes, overrides


@app.post("/api/scan")
async def scan_screenshot(
    request: Request,
    room: str = Query(default="default"),
    mode: Optional[str] = Query(default=None),
    player_tag: Optional[str] = Query(default=None),
    supercell_token: Optional[str] = Query(default=None),
    gemini_api_key: Optional[str] = Query(default=None),
    supercell_base_url: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    started = time.perf_counter()
    img_bytes, overrides = await _extract_image_and_overrides(request)

    room_id = sanitize_room_id(overrides.get("room") or room)
    rec = store.get_or_create(room_id)

    effective_mode = rec.game_mode
    raw_mode = overrides.get("mode") or mode
    if raw_mode:
        try:
            effective_mode = GameMode(raw_mode.upper())
            rec.game_mode = effective_mode
        except ValueError:
            pass

    if overrides.get("player_tag") or player_tag:
        rec.player_tag = (overrides.get("player_tag") or player_tag or "").strip()

    g_key = rec.effective_gemini_key(overrides.get("gemini_api_key") or gemini_api_key)
    sc_token = rec.effective_supercell_token(overrides.get("supercell_token") or supercell_token)
    sc_base = rec.effective_base_url(overrides.get("supercell_base_url") or supercell_base_url)

    if not g_key:
        raise HTTPException(status_code=400, detail="Не настроен Gemini API Key (env GEMINI_API_KEY или настройки комнаты)")
    if not sc_token:
        raise HTTPException(status_code=400, detail="Не настроен Supercell API Token (env SUPERCELL_API_TOKEN или настройки комнаты)")

    rec.is_scanning = True
    rec.error_message = None
    rec.status_message = "Распознавание ника и клана через Gemini Vision..."
    store.publish(rec)

    try:
        cropped_jpeg = crop_and_encode_header(img_bytes)
        scan_result = await gemini_client.scan_top_bar(g_key, cropped_jpeg)
        rec.last_scan_result = scan_result
        rec.status_message = (
            f"Найден: {scan_result.opponent_name} "
            f"({scan_result.clan_name or 'Без клана'}). Поиск колод..."
        )
        store.publish(rec)

        # Fetch opponent and (if needed) my decks in parallel
        need_my_decks = bool(rec.player_tag and not rec.my_decks)
        if need_my_decks:
            enemy_res, my_res = await asyncio.gather(
                supercell_client.find_opponent_by_clan_bridge(
                    sc_base,
                    sc_token,
                    scan_result.opponent_name,
                    scan_result.clan_name,
                    scan_result.opponent_trophies,
                    effective_mode,
                ),
                supercell_client.fetch_player_with_decks(
                    sc_base, sc_token, rec.player_tag, effective_mode
                ),
                return_exceptions=True,
            )
            if isinstance(my_res, tuple):
                store.apply_my_decks(rec, my_res[0], my_res[1])
            if isinstance(enemy_res, Exception):
                raise enemy_res
        else:
            enemy_res = await supercell_client.find_opponent_by_clan_bridge(
                sc_base,
                sc_token,
                scan_result.opponent_name,
                scan_result.clan_name,
                scan_result.opponent_trophies,
                effective_mode,
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        rec.last_scan_duration_ms = elapsed_ms
        rec.is_scanning = False

        if not enemy_res["found"]:
            rec.enemy_match = None
            rec.enemy_profile = None
            rec.enemy_decks = []
            rec.enemy_deck_statuses = {}
            rec.is_suspected_bot = True
            rec.bot_message = enemy_res["reason"]
            rec.status_message = enemy_res["reason"]
            public = store.publish(rec)
            return {
                "ok": True,
                "room_id": room_id,
                "is_bot": True,
                "summary": f"🤖 {scan_result.opponent_name}: вероятно ИИ-бот",
                "state": public.model_dump(),
            }

        rec.enemy_match = enemy_res["match"]
        rec.enemy_profile = enemy_res["profile"]
        rec.enemy_decks = enemy_res["decks"]
        rec.enemy_deck_statuses = {i: DeckDuelStatus.AVAILABLE for i in range(len(rec.enemy_decks))}
        rec.is_suspected_bot = False
        rec.bot_message = None
        if rec.enemy_decks:
            rec.status_message = (
                f"Найдено колод: {len(rec.enemy_decks)} ({effective_mode.short_title}) за {elapsed_ms} мс"
            )
        else:
            rec.status_message = (
                f"Игрок {rec.enemy_profile.name} найден, но колоды для «{effective_mode.short_title}» отсутствуют в последних 25 боях."
            )

        public = store.publish(rec)
        first_win = public.per_enemy_ref_win_pct.get(0)
        win_str = f" • Шанс {first_win}%" if first_win is not None else ""
        summary = f"⚡ {rec.enemy_profile.name}: {len(rec.enemy_decks)} кол.{win_str}"
        return {
            "ok": True,
            "room_id": room_id,
            "is_bot": False,
            "summary": summary,
            "state": public.model_dump(),
        }

    except Exception as exc:
        rec.is_scanning = False
        rec.error_message = str(exc)
        rec.status_message = f"Ошибка сканирования: {exc}"
        store.publish(rec)
        raise HTTPException(status_code=502, detail=str(exc))
