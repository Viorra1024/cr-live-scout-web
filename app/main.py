from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from .gemini_client import GeminiClient
from .image_processor import crop_and_encode_header
from .models import DeckDuelStatus, GameMode, PipLayoutMode, RoomConfigUpdate
from .pip_media import build_room_pip_mp4, fetch_icon_bytes
from .room_store import RoomStore, sanitize_room_id
from .supercell_client import SupercellClient, normalize_tag

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="CR Live Scout — iOS PiP Web Companion", version="2.0.0")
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


class ActiveDeckBody(BaseModel):
    deck_index: int


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/room/{room_id}", response_class=HTMLResponse)
async def room_page(room_id: str) -> FileResponse:
    store.get_or_create(room_id)
    return FileResponse(STATIC_DIR / "room.html")


@app.get("/api/icon-proxy")
async def icon_proxy(url: str = Query(...)) -> Response:
    """Same-origin proxy for Clash Royale CDN card icons so <canvas> never gets CORS-tainted on iOS Safari."""
    data = await fetch_icon_bytes(url)
    if not data:
        raise HTTPException(status_code=404, detail="Icon unavailable or disallowed host")
    return Response(
        content=data,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


def _parse_byte_range(range_header: str, total_size: int) -> Optional[tuple[int, int]]:
    """Parses a single HTTP Range header (e.g. 'bytes=0-1', 'bytes=100-', 'bytes=-500')."""
    if not range_header or not range_header.lower().startswith("bytes="):
        return None
    spec = range_header.split("=", 1)[1].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_str, end_str = spec.split("-", 1)
    try:
        if start_str == "":
            suffix = int(end_str)
            if suffix <= 0:
                return None
            start = max(0, total_size - suffix)
            end = total_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str != "" else total_size - 1
    except ValueError:
        return None
    if start < 0 or start >= total_size or end < start:
        return None
    end = min(end, total_size - 1)
    return start, end


@app.api_route("/api/room/{room_id}/pip.mp4", methods=["GET", "HEAD"])
async def room_pip_mp4(
    room_id: str,
    request: Request,
    layout: Optional[PipLayoutMode] = Query(default=None),
) -> Response:
    """H.264 MP4 (yuv420p, +faststart) with full HTTP Range (206) support required by iOS Safari."""
    room = store.get_or_create(room_id)
    mp4_bytes = await build_room_pip_mp4(room.to_public(), layout_override=layout)
    total = len(mp4_bytes)
    base_headers = {
        "Cache-Control": "no-store",
        "Accept-Ranges": "bytes",
        "Content-Type": "video/mp4",
    }

    if request.method == "HEAD":
        return Response(
            content=b"",
            status_code=200,
            media_type="video/mp4",
            headers={**base_headers, "Content-Length": str(total)},
        )

    range_header = request.headers.get("range")
    if range_header:
        parsed = _parse_byte_range(range_header, total)
        if parsed is None:
            return Response(
                content=b"",
                status_code=416,
                headers={**base_headers, "Content-Range": f"bytes */{total}"},
            )
        start, end = parsed
        chunk = mp4_bytes[start : end + 1]
        return Response(
            content=chunk,
            status_code=206,
            media_type="video/mp4",
            headers={
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{total}",
                "Content-Length": str(len(chunk)),
            },
        )

    return Response(
        content=mp4_bytes,
        status_code=200,
        media_type="video/mp4",
        headers={**base_headers, "Content-Length": str(total)},
    )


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
            yield f"data: {room.to_public().model_dump_json()}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=15.0)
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
    if room.player_tag and room.effective_supercell_token() and not room.my_decks:
        try:
            profile, decks = await supercell_client.fetch_player_with_decks(
                room.effective_base_url(),
                room.effective_supercell_token(),
                room.player_tag,
                room.effective_mode,
            )
            public = store.apply_my_decks(room, profile, decks, room.effective_mode)
        except Exception as exc:
            room.error_message = f"Не удалось загрузить ваш профиль: {exc}"
            public = store.publish(room)
    return public.model_dump()


@app.post("/api/rooms/{room_id}/my-profile/refresh")
async def refresh_my_profile(room_id: str) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    token = room.effective_supercell_token()
    if not token or not room.player_tag:
        raise HTTPException(status_code=400, detail="Укажите my_tag и SUPERCELL_API_TOKEN")
    try:
        profile, decks = await supercell_client.fetch_player_with_decks(
            room.effective_base_url(), token, room.player_tag, room.effective_mode
        )
        room.error_message = None
        room.status_message = f"Мои колоды обновлены ({len(decks)} шт.)"
        return store.apply_my_decks(room, profile, decks, room.effective_mode).model_dump()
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


@app.post("/api/rooms/{room_id}/select-enemy-deck")
async def select_enemy_deck(room_id: str, body: ActiveDeckBody) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    return store.select_active_enemy_deck(room, body.deck_index).model_dump()


@app.post("/api/rooms/{room_id}/reset-duel")
async def reset_duel(room_id: str) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    return store.reset_duel(room).model_dump()


@app.post("/api/rooms/{room_id}/clear")
async def clear_room(room_id: str) -> dict[str, Any]:
    room = store.get_or_create(room_id)
    return store.clear_enemy(room).model_dump()


async def _extract_image_and_params(request: Request) -> tuple[bytes, dict[str, Optional[str]]]:
    ctype = (request.headers.get("content-type") or "").lower()
    overrides: dict[str, Optional[str]] = {}
    param_keys = (
        "room", "room_id", "my_tag", "player_tag", "mode",
        "supercell_token", "gemini_api_key", "gemini_key", "supercell_base_url",
    )

    if "multipart/form-data" in ctype:
        form = await request.form()
        upload = form.get("file") or form.get("image") or form.get("screenshot")
        if upload is None:
            for _, val in form.multi_items():
                if hasattr(val, "read"):
                    upload = val
                    break
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Скриншот не найден в multipart-запросе")
        img_bytes = await upload.read()
        for k in param_keys:
            val = form.get(k)
            if isinstance(val, str) and val.strip():
                overrides[k] = val.strip()
        return img_bytes, overrides

    if "application/json" in ctype:
        data = await request.json()
        b64 = str(data.get("image_base64") or data.get("image") or "").strip()
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        if not b64:
            raise HTTPException(status_code=400, detail="Поле image_base64 пустое")
        img_bytes = base64.b64decode(b64)
        for k in param_keys:
            val = data.get(k)
            if isinstance(val, str) and val.strip():
                overrides[k] = val.strip()
        return img_bytes, overrides

    img_bytes = await request.body()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Пустое тело запроса — передайте скриншот")
    return img_bytes, overrides


@app.post("/api/scan")
async def scan_screenshot(
    request: Request,
    room: Optional[str] = Query(default=None),
    room_id: Optional[str] = Query(default=None),
    my_tag: Optional[str] = Query(default=None),
    player_tag: Optional[str] = Query(default=None),
    mode: Optional[str] = Query(default=None),
    gemini_key: Optional[str] = Query(default=None),
    gemini_api_key: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    started = time.perf_counter()
    img_bytes, overrides = await _extract_image_and_params(request)

    raw_room = overrides.get("room_id") or overrides.get("room") or room_id or room or "default"
    rid = sanitize_room_id(raw_room)
    rec = store.get_or_create(rid)

    incoming_tag = overrides.get("my_tag") or overrides.get("player_tag") or my_tag or player_tag
    if incoming_tag:
        norm_t = normalize_tag(incoming_tag)
        if norm_t and norm_t != rec.player_tag:
            rec.player_tag = norm_t
            rec.my_decks = []

    header_g_key = (request.headers.get("x-gemini-api-key") or "").strip() or None
    user_g_key = (
        header_g_key
        or gemini_key
        or gemini_api_key
        or overrides.get("gemini_key")
        or overrides.get("gemini_api_key")
    )
    g_key = rec.effective_gemini_key(user_g_key)
    sc_token = rec.effective_supercell_token(overrides.get("supercell_token"))
    sc_base = rec.effective_base_url(overrides.get("supercell_base_url"))

    if not g_key:
        raise HTTPException(status_code=400, detail="Укажите свой Gemini API Key в настройках комнаты")
    if not sc_token:
        raise HTTPException(status_code=400, detail="Не задан SUPERCELL_API_TOKEN (переменная окружения или настройки комнаты)")

    rec.is_scanning = True
    rec.error_message = None
    rec.is_name_hidden = False
    rec.is_not_found_in_clans = False
    rec.is_suspected_bot = False
    rec.status_message = "Сканирую скриншот..."
    store.publish(rec)

    try:
        cropped_jpeg = crop_and_encode_header(img_bytes)
        ocr_t0 = time.perf_counter()
        scan_res = await gemini_client.scan_top_bar(g_key, cropped_jpeg)
        ocr_ms = int((time.perf_counter() - ocr_t0) * 1000)
        rec.last_scan_result = scan_res
        rec.detected_mode_raw = scan_res.detected_mode

        # Resolve mode: explicit query param > auto-detected OCR mode > room fallback mode
        explicit_mode = overrides.get("mode") or mode
        resolved_mode: Optional[GameMode] = None
        if explicit_mode:
            resolved_mode = GameMode.from_detected_mode(explicit_mode)
            if resolved_mode is None:
                try:
                    resolved_mode = GameMode(explicit_mode.upper())
                except ValueError:
                    resolved_mode = None
        if resolved_mode is None and rec.auto_detect_mode:
            resolved_mode = GameMode.from_detected_mode(scan_res.detected_mode)
        effective_mode = resolved_mode or rec.fallback_game_mode
        rec.effective_mode = effective_mode

        if scan_res.name_hidden:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            rec.is_scanning = False
            rec.is_name_hidden = True
            rec.enemy_match = None
            rec.enemy_profile = None
            rec.enemy_decks = []
            rec.enemy_deck_statuses = {}
            rec.last_scan_duration_ms = elapsed_ms
            rec.scan_seq += 1
            rec.status_message = "Ник скрыт режимом"
            public = store.publish(rec)
            return {
                "ok": True,
                "room_id": rid,
                "name_hidden": True,
                "status": "Ник скрыт режимом",
                "summary": "🙈 Ник скрыт режимом",
                "state": public.model_dump(),
            }

        rec.status_message = f"Поиск «{scan_res.opponent_name}» ({effective_mode.short_title})..."
        store.publish(rec)

        need_my = bool(rec.player_tag and not rec.my_decks)
        if need_my:
            enemy_res, my_res = await asyncio.gather(
                supercell_client.find_opponent_cascade(
                    sc_base, sc_token, scan_res, effective_mode, ocr_duration_ms=ocr_ms
                ),
                supercell_client.fetch_player_with_decks(sc_base, sc_token, rec.player_tag, effective_mode),
                return_exceptions=True,
            )
            if isinstance(my_res, tuple):
                store.apply_my_decks(rec, my_res[0], my_res[1], effective_mode)
            if isinstance(enemy_res, Exception):
                raise enemy_res
        else:
            enemy_res = await supercell_client.find_opponent_cascade(
                sc_base, sc_token, scan_res, effective_mode, ocr_duration_ms=ocr_ms
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        rec.last_scan_duration_ms = elapsed_ms
        rec.is_scanning = False
        rec.scan_seq += 1

        if enemy_res["status"] == "not_found_in_clans":
            rec.enemy_match = None
            rec.enemy_profile = None
            rec.enemy_decks = []
            rec.enemy_deck_statuses = {}
            rec.enemy_last_battle_time = None
            rec.enemy_search_source = None
            rec.is_not_found_in_clans = True
            rec.is_suspected_bot = False
            rec.search_diagnostic = enemy_res["reason"]
            rec.royale_api_url = enemy_res.get("royale_api_url")
            rec.bot_message = enemy_res["reason"]
            is_clanless_msg = enemy_res["reason"].startswith("Без клана")
            rec.status_message = (
                enemy_res["reason"]
                if is_clanless_msg
                else f"Не найден в кланах ({enemy_res['reason']})"
            )
            public = store.publish(rec)
            return {
                "ok": True,
                "room_id": rid,
                "is_bot": False,
                "not_found_in_clans": True,
                "clans_checked": enemy_res.get("clans_checked", 0),
                "ocr_model": scan_res.model_used,
                "timings": enemy_res.get("timings", ""),
                "diagnostic": rec.search_diagnostic or "",
                "royale_api_url": rec.royale_api_url,
                "summary": (
                    f"🔎 Без клана: {scan_res.opponent_name} (не найден)"
                    if is_clanless_msg
                    else f"🔎 Не найден в кланах: {enemy_res['searched_name']}"
                ),
                "state": public.model_dump(),
            }

        if enemy_res["status"] == "bot":
            rec.enemy_match = None
            rec.enemy_profile = None
            rec.enemy_decks = []
            rec.enemy_deck_statuses = {}
            rec.enemy_last_battle_time = None
            rec.enemy_search_source = None
            rec.is_not_found_in_clans = False
            rec.is_suspected_bot = True
            rec.search_diagnostic = enemy_res["reason"]
            rec.royale_api_url = enemy_res.get("royale_api_url")
            rec.bot_message = enemy_res["reason"]
            rec.status_message = enemy_res["reason"]
            is_clanless_msg = enemy_res["reason"].startswith("Без клана")
            public = store.publish(rec)
            return {
                "ok": True,
                "room_id": rid,
                "is_bot": True,
                "clans_checked": enemy_res.get("clans_checked", 0),
                "ocr_model": scan_res.model_used,
                "timings": enemy_res.get("timings", ""),
                "diagnostic": rec.search_diagnostic or "",
                "royale_api_url": rec.royale_api_url,
                "summary": (
                    f"🔎 Без клана: {scan_res.opponent_name} (не найден)"
                    if is_clanless_msg
                    else f"🤖 {scan_res.opponent_name}: вероятно ИИ-бот"
                ),
                "state": public.model_dump(),
            }

        rec.enemy_match = enemy_res["match"]
        rec.enemy_profile = enemy_res["profile"]
        rec.enemy_decks = enemy_res["decks"]
        rec.enemy_deck_statuses = {i: DeckDuelStatus.AVAILABLE for i in range(len(rec.enemy_decks))}
        rec.active_enemy_deck_index = 0
        rec.enemy_last_battle_time = enemy_res.get("last_battle_time")
        rec.enemy_search_source = enemy_res.get("search_source")
        rec.is_not_found_in_clans = False
        rec.is_suspected_bot = False
        rec.search_diagnostic = enemy_res.get("timings") or None
        rec.royale_api_url = None
        rec.bot_message = None

        public = store.publish(rec)
        age_txt = f" • {public.enemy_last_battle_age}" if public.enemy_last_battle_age else ""
        rec.status_message = (
            f"{rec.enemy_profile.name}: {len(rec.enemy_decks)} кол. ({effective_mode.short_title}){age_txt}"
            if rec.enemy_decks
            else f"{rec.enemy_profile.name}: колоды «{effective_mode.short_title}» не найдены в 25 боях"
        )
        public = store.publish(rec)

        win0 = public.per_enemy_ref_win_pct.get(0)
        win_txt = f" • {win0}%" if win0 is not None else ""
        return {
            "ok": True,
            "room_id": rid,
            "is_bot": False,
            "name_hidden": False,
            "detected_mode": scan_res.detected_mode,
            "effective_mode": effective_mode.value,
            "clans_checked": enemy_res.get("clans_checked", 0),
            "ocr_model": scan_res.model_used,
            "timings": enemy_res.get("timings", ""),
            "diagnostic": rec.search_diagnostic or "",
            "summary": f"⚡ {rec.enemy_profile.name}: {len(rec.enemy_decks)} кол.{win_txt}{age_txt}",
            "state": public.model_dump(),
        }

    except Exception as exc:
        rec.is_scanning = False
        rec.error_message = str(exc)
        rec.status_message = f"Ошибка: {exc}"
        store.publish(rec)
        raise HTTPException(status_code=502, detail=str(exc))


class TagLookupBody(BaseModel):
    tag: str


@app.post("/api/rooms/{room_id}/lookup-tag")
async def lookup_enemy_by_tag(room_id: str, body: TagLookupBody) -> dict[str, Any]:
    rec = store.get_or_create(room_id)
    token = rec.effective_supercell_token()
    if not token:
        raise HTTPException(status_code=400, detail="Не задан SUPERCELL_API_TOKEN")
    try:
        medals = rec.last_scan_result.league_medals if rec.last_scan_result else None
        found = await supercell_client.fetch_opponent_by_tag(
            rec.effective_base_url(), token, body.tag, rec.effective_mode, league_medals=medals
        )
        rec.enemy_match = found["match"]
        rec.enemy_profile = found["profile"]
        rec.enemy_decks = found["decks"]
        rec.enemy_deck_statuses = {i: DeckDuelStatus.AVAILABLE for i in range(len(rec.enemy_decks))}
        rec.active_enemy_deck_index = 0
        rec.enemy_last_battle_time = found.get("last_battle_time")
        rec.enemy_search_source = found.get("search_source")
        rec.is_name_hidden = False
        rec.is_not_found_in_clans = False
        rec.is_suspected_bot = False
        rec.search_diagnostic = None
        rec.royale_api_url = None
        rec.error_message = None
        rec.scan_seq += 1
        rec.status_message = f"Загружен {rec.enemy_profile.name} ({rec.enemy_profile.tag})"
        return store.publish(rec).model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
