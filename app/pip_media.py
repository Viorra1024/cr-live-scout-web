from __future__ import annotations

import asyncio
import io
import os
import shutil
import subprocess
import tempfile
from typing import Optional
from urllib.parse import urlparse

import httpx
from PIL import Image, ImageDraw, ImageFont

from .models import CardForm, CardInfo, PipLayoutMode, RoomStatePublic

ALLOWED_ICON_HOSTS = {
    "api-assets.clashroyale.com",
    "cdn.royaleapi.com",
    "royaleapi.github.io",
}

_ICON_CACHE: dict[str, bytes] = {}
_MP4_CACHE: dict[tuple[str, int, str], bytes] = {}


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


async def fetch_icon_bytes(url: str) -> Optional[bytes]:
    clean = (url or "").strip()
    if not clean:
        return None
    if clean in _ICON_CACHE:
        return _ICON_CACHE[clean]

    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in ALLOWED_ICON_HOSTS:
        return None

    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get(clean)
            if r.status_code == 200 and r.content:
                if len(_ICON_CACHE) > 400:
                    _ICON_CACHE.pop(next(iter(_ICON_CACHE)), None)
                _ICON_CACHE[clean] = r.content
                return r.content
    except Exception:
        return None
    return None


def _draw_card_tile(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    card: CardInfo,
    icon_bytes: Optional[bytes],
    x: int,
    y: int,
    w: int,
    h: int,
) -> None:
    if card.card_form == CardForm.EVOLUTION:
        bg, border = (46, 16, 101), (168, 85, 247)
    elif card.card_form in (CardForm.HERO, CardForm.CHAMPION):
        bg, border = (66, 32, 6), (250, 204, 21)
    else:
        bg, border = (24, 34, 53), (45, 62, 88)

    draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=bg, outline=border, width=2)

    if icon_bytes:
        try:
            with Image.open(io.BytesIO(icon_bytes)) as ic:
                ic = ic.convert("RGBA")
                ic.thumbnail((max(16, w - 8), max(16, h - 8)), Image.Resampling.LANCZOS)
                ix = x + (w - ic.width) // 2
                iy = y + (h - ic.height) // 2
                canvas.paste(ic, (ix, iy), ic)
        except Exception:
            pass
    else:
        f_small = _load_font(12, bold=True)
        draw.text((x + 6, y + h // 2 - 7), card.name[:9], fill=(226, 232, 240), font=f_small)

    # Elixir circle (top-left)
    r = 10
    draw.ellipse([x + 3, y + 3, x + 3 + 2 * r, y + 3 + 2 * r], fill=(147, 51, 234), outline=(233, 213, 255))
    f_el = _load_font(11, bold=True)
    draw.text((x + 9, y + 6), str(card.elixir_cost), fill=(255, 255, 255), font=f_el)

    # EVO / HERO badge (top-right)
    if card.card_form != CardForm.NORMAL:
        label = "EVO" if card.card_form == CardForm.EVOLUTION else "HERO" if card.card_form == CardForm.HERO else "★"
        b_bg = (147, 51, 234) if card.card_form == CardForm.EVOLUTION else (234, 179, 8)
        b_fg = (255, 255, 255) if card.card_form == CardForm.EVOLUTION else (15, 23, 42)
        bw = 34 if len(label) > 1 else 18
        draw.rounded_rectangle([x + w - bw - 3, y + 3, x + w - 3, y + 19], radius=4, fill=b_bg)
        draw.text((x + w - bw + 1, y + 5), label, fill=b_fg, font=_load_font(9, bold=True))


async def render_pip_frame(state: RoomStatePublic, layout: PipLayoutMode) -> Image.Image:
    is_strip = layout == PipLayoutMode.STRIP_8X1
    width, height = (960, 180) if is_strip else (640, 320)

    img = Image.new("RGB", (width, height), (11, 17, 32))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([2, 2, width - 3, height - 3], radius=16, fill=(15, 23, 42), outline=(51, 65, 85), width=2)

    f_title = _load_font(20 if is_strip else 19, bold=True)
    f_sub = _load_font(14, bold=False)

    if state.is_scanning:
        draw.text((24, height // 2 - 22), "⚡ CR Live Scout • Сканирование...", fill=(96, 165, 250), font=f_title)
        draw.text((24, height // 2 + 6), state.status_message[:75], fill=(203, 213, 225), font=f_sub)
        return img

    if state.is_name_hidden:
        draw.text((24, height // 2 - 20), "Ник скрыт режимом", fill=(250, 204, 21), font=f_title)
        draw.text((24, height // 2 + 8), "Жду следующий скан...", fill=(148, 163, 184), font=f_sub)
        return img

    if state.is_suspected_bot:
        opp = state.last_scan_result.opponent_name if state.last_scan_result else "Враг"
        draw.text((24, height // 2 - 20), f"Вероятно ИИ-бот: {opp}", fill=(251, 146, 60), font=f_title)
        draw.text((24, height // 2 + 8), (state.bot_message or "")[:80], fill=(203, 213, 225), font=f_sub)
        return img

    if not state.enemy_decks:
        msg = state.error_message or "Жду скан"
        col = (248, 113, 113) if state.error_message else (147, 197, 253)
        draw.text((28, height // 2 - 22), f"⚡ CR Live Scout • #{state.room_id}", fill=(248, 250, 252), font=f_title)
        draw.text((28, height // 2 + 8), msg[:80], fill=col, font=f_sub)
        return img

    idx = max(0, min(state.active_enemy_deck_index, len(state.enemy_decks) - 1))
    deck = state.enemy_decks[idx]
    enemy_name = state.enemy_profile.name if state.enemy_profile else "Враг"
    win_pct = state.per_enemy_ref_win_pct.get(idx)
    age = deck.battle_age or state.enemy_last_battle_age
    header_parts = [
        f"{idx + 1}/{len(state.enemy_decks)}",
        enemy_name[:18],
        f"{deck.avg_elixir} эл.",
    ]
    if win_pct is not None:
        header_parts.append(f"Шанс {win_pct}%")
    if age:
        header_parts.append(age)

    chances = state.per_enemy_my_win_chances.get(idx) or []
    if chances:
        chips_str = "  ".join(f"К{c.deck_index + 1}:{c.win_chance_percent}%" for c in chances[:4])
        header_parts.append(chips_str)

    draw.text((14, 8), " • ".join(header_parts)[:105], fill=(248, 250, 252), font=_load_font(14, bold=True))

    icons = await asyncio.gather(*(fetch_icon_bytes(c.effective_icon_url or c.icon_url) for c in deck.cards[:8]))

    if is_strip:
        pad_x, top_y, gap = 12, 34, 8
        tile_w = (width - 2 * pad_x - 7 * gap) // 8
        tile_h = height - top_y - 10
        for i, card in enumerate(deck.cards[:8]):
            cx = pad_x + i * (tile_w + gap)
            _draw_card_tile(img, draw, card, icons[i], cx, top_y, tile_w, tile_h)
    else:
        pad_x, top_y, gap = 16, 36, 10
        tile_w = (width - 2 * pad_x - 3 * gap) // 4
        tile_h = (height - top_y - 14 - gap) // 2
        for i, card in enumerate(deck.cards[:8]):
            r_i, c_i = divmod(i, 4)
            cx = pad_x + c_i * (tile_w + gap)
            cy = top_y + r_i * (tile_h + gap)
            _draw_card_tile(img, draw, card, icons[i], cx, cy, tile_w, tile_h)

    return img


def _encode_looped_mp4_sync(frame: Image.Image) -> bytes:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg не установлен на сервере")

    with tempfile.TemporaryDirectory() as tmpdir:
        png_path = os.path.join(tmpdir, "frame.png")
        mp4_path = os.path.join(tmpdir, "pip.mp4")
        frame.save(png_path, format="PNG")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-loop", "1",
            "-framerate", "2",
            "-i", png_path,
            "-t", "2",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-tune", "stillimage",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            mp4_path,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        if proc.returncode != 0 or not os.path.exists(mp4_path):
            raise RuntimeError(f"Ошибка кодирования pip.mp4: {proc.stderr.decode(errors='ignore')[:200]}")
        with open(mp4_path, "rb") as f:
            return f.read()


async def build_room_pip_mp4(state: RoomStatePublic, layout_override: Optional[PipLayoutMode] = None) -> bytes:
    layout = layout_override or state.config.pip_layout
    cache_key = (state.room_id, state.version, layout.value)
    cached = _MP4_CACHE.get(cache_key)
    if cached:
        return cached

    frame = await render_pip_frame(state, layout)
    mp4_bytes = await asyncio.to_thread(_encode_looped_mp4_sync, frame)
    if len(_MP4_CACHE) > 24:
        _MP4_CACHE.pop(next(iter(_MP4_CACHE)), None)
    _MP4_CACHE[cache_key] = mp4_bytes
    return mp4_bytes
