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

SECONDS_PER_DECK = 10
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
    """Full-bleed elixir-free card tile: no dark box/padding on normal cards, thin outline+badge for EVO/HERO."""
    is_special = card.card_form != CardForm.NORMAL
    inset = 2 if is_special else 0

    if icon_bytes:
        try:
            with Image.open(io.BytesIO(icon_bytes)) as ic:
                ic = ic.convert("RGBA")
                target_w = max(18, w - inset * 2)
                target_h = max(18, h - inset * 2)
                scale = min(target_w / ic.width, target_h / ic.height)
                nw = max(18, int(round(ic.width * scale)))
                nh = max(18, int(round(ic.height * scale)))
                ic = ic.resize((nw, nh), Image.Resampling.LANCZOS)
                ix = x + (w - nw) // 2
                iy = y + (h - nh) // 2
                canvas.paste(ic, (ix, iy), ic)
        except Exception:
            pass
    else:
        draw.rounded_rectangle([x, y, x + w, y + h], radius=6, fill=(22, 32, 50))
        f_small = _load_font(12, bold=True)
        draw.text((x + 4, y + h // 2 - 7), card.name[:9], fill=(226, 232, 240), font=f_small)

    # Thin colored outline + corner badge ONLY for EVO / HERO / Champion
    if is_special:
        border = (168, 85, 247) if card.card_form == CardForm.EVOLUTION else (250, 204, 21)
        draw.rounded_rectangle([x, y, x + w, y + h], radius=7, outline=border, width=3)
        label = "EVO" if card.card_form == CardForm.EVOLUTION else "HERO" if card.card_form == CardForm.HERO else "★"
        b_bg = (147, 51, 234) if card.card_form == CardForm.EVOLUTION else (234, 179, 8)
        b_fg = (255, 255, 255) if card.card_form == CardForm.EVOLUTION else (15, 23, 42)
        bw = 34 if len(label) > 1 else 18
        draw.rounded_rectangle([x + w - bw - 2, y + 2, x + w - 2, y + 16], radius=4, fill=b_bg)
        draw.text((x + w - bw + 2, y + 3), label, fill=b_fg, font=_load_font(9, bold=True))


async def render_pip_frame(
    state: RoomStatePublic,
    layout: PipLayoutMode,
    deck_index: Optional[int] = None,
) -> Image.Image:
    is_strip = layout == PipLayoutMode.STRIP_8X1
    # Bottom safe-area (~22%) is applied STRICTLY to MP4 8x1 mode so iOS -10s/+10s controls stay clear.
    # 4x2 grid uses minimal 6px bottom padding for maximum card size.
    width, height = (960, 220) if is_strip else (640, 320)
    safe_bottom = int(height * 0.22) if is_strip else 6

    img = Image.new("RGB", (width, height), (8, 13, 26))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([1, 1, width - 2, height - 2], radius=12, fill=(13, 20, 36), outline=(38, 52, 74), width=1)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(14, bold=False)

    if state.is_scanning:
        draw.text((20, (height - safe_bottom) // 2 - 18), "⚡ CR Live Scout • Сканирование...", fill=(96, 165, 250), font=f_title)
        draw.text((20, (height - safe_bottom) // 2 + 8), state.status_message[:75], fill=(203, 213, 225), font=f_sub)
        return img

    if state.is_name_hidden:
        draw.text((20, (height - safe_bottom) // 2 - 18), "Ник скрыт режимом", fill=(250, 204, 21), font=f_title)
        draw.text((20, (height - safe_bottom) // 2 + 8), "Жду следующий скан...", fill=(148, 163, 184), font=f_sub)
        return img

    if state.is_not_found_in_clans:
        opp = state.last_scan_result.opponent_name if state.last_scan_result else "Игрок"
        draw.text((20, (height - safe_bottom) // 2 - 18), f"Не найден в кланах: {opp}", fill=(147, 197, 253), font=f_title)
        draw.text((20, (height - safe_bottom) // 2 + 8), (state.search_diagnostic or "")[:80], fill=(203, 213, 225), font=f_sub)
        return img

    if state.is_suspected_bot:
        opp = state.last_scan_result.opponent_name if state.last_scan_result else "Враг"
        draw.text((20, (height - safe_bottom) // 2 - 18), f"Вероятно ИИ-бот: {opp}", fill=(251, 146, 60), font=f_title)
        draw.text((20, (height - safe_bottom) // 2 + 8), (state.bot_message or "")[:80], fill=(203, 213, 225), font=f_sub)
        return img

    if not state.enemy_decks:
        msg = state.error_message or "Жду скан"
        col = (248, 113, 113) if state.error_message else (147, 197, 253)
        draw.text((20, (height - safe_bottom) // 2 - 18), f"⚡ CR Live Scout • #{state.room_id}", fill=(248, 250, 252), font=f_title)
        draw.text((20, (height - safe_bottom) // 2 + 8), msg[:80], fill=col, font=f_sub)
        return img

    idx = deck_index if deck_index is not None else state.active_enemy_deck_index
    idx = max(0, min(idx, len(state.enemy_decks) - 1))
    deck = state.enemy_decks[idx]
    enemy_name = state.enemy_profile.name if state.enemy_profile else "Враг"
    win_pct = state.per_enemy_ref_win_pct.get(idx)
    age = deck.battle_age or state.enemy_last_battle_age
    is_used = (state.enemy_deck_statuses.get(idx) or "AVAILABLE") == "USED"

    header_parts = [f"{idx + 1}/{len(state.enemy_decks)}", enemy_name[:16], f"{deck.avg_elixir} эл."]
    if deck.source_label.startswith("из "):
        header_parts.append(deck.source_label)
    if win_pct is not None:
        header_parts.append(f"{win_pct}%")
    if age:
        header_parts.append(age)
    if is_used:
        header_parts.append("✓ СЫГРАНА")

    chances = state.per_enemy_my_win_chances.get(idx) or []
    if chances and state.config.show_my_war_win_pct:
        chips_str = "  ".join(f"К{c.deck_index + 1}:{c.win_chance_percent}%" for c in chances[:4])
        header_parts.append(chips_str)

    draw.text((8, 4), " • ".join(header_parts)[:108], fill=(248, 250, 252), font=_load_font(13, bold=True))

    icons = await asyncio.gather(*(fetch_icon_bytes(c.effective_icon_url or c.icon_url) for c in deck.cards[:8]))

    if is_strip:
        pad_x, top_y, gap = 6, 22, 4
        tile_w = (width - 2 * pad_x - 7 * gap) // 8
        tile_h = height - top_y - safe_bottom
        for i, card in enumerate(deck.cards[:8]):
            cx = pad_x + i * (tile_w + gap)
            _draw_card_tile(img, draw, card, icons[i], cx, top_y, tile_w, tile_h)
        if len(state.enemy_decks) > 1:
            draw.text(
                (10, height - 22),
                f"Колода {idx + 1}/{len(state.enemy_decks)} • -10с / +10с",
                fill=(100, 116, 139),
                font=_load_font(11, bold=False),
            )
    else:
        pad_x, top_y, gap = 6, 22, 5
        tile_w = (width - 2 * pad_x - 3 * gap) // 4
        tile_h = (height - top_y - safe_bottom - gap) // 2
        for i, card in enumerate(deck.cards[:8]):
            r_i, c_i = divmod(i, 4)
            cx = pad_x + c_i * (tile_w + gap)
            cy = top_y + r_i * (tile_h + gap)
            _draw_card_tile(img, draw, card, icons[i], cx, cy, tile_w, tile_h)

    return img


def _encode_slides_mp4_sync(frames: list[Image.Image], seconds_per_frame: int) -> bytes:
    """Encodes 1..4 deck slides into a single H.264 MP4 (e.g. 40s = 4 x 10s for iOS -10s/+10s skipping)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg не установлен на сервере")

    with tempfile.TemporaryDirectory() as tmpdir:
        concat_path = os.path.join(tmpdir, "slides.txt")
        mp4_path = os.path.join(tmpdir, "pip.mp4")

        lines: list[str] = []
        for idx, frame in enumerate(frames):
            png_path = os.path.join(tmpdir, f"slide_{idx}.png")
            frame.save(png_path, format="PNG")
            lines.append(f"file '{png_path}'")
            lines.append(f"duration {seconds_per_frame}")
        # FFmpeg concat demuxer requires repeating the last file entry so its duration is honored
        last_png = os.path.join(tmpdir, f"slide_{len(frames) - 1}.png")
        lines.append(f"file '{last_png}'")

        with open(concat_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", concat_path,
            "-r", "2",
            "-g", "20",
            "-c:v", "libx264",
            "-profile:v", "baseline",
            "-level", "3.1",
            "-preset", "ultrafast",
            "-tune", "stillimage",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            mp4_path,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
        if proc.returncode != 0 or not os.path.exists(mp4_path):
            raise RuntimeError(f"Ошибка кодирования pip.mp4: {proc.stderr.decode(errors='ignore')[:220]}")
        with open(mp4_path, "rb") as f:
            return f.read()


async def build_room_pip_mp4(state: RoomStatePublic, layout_override: Optional[PipLayoutMode] = None) -> bytes:
    layout = layout_override or state.config.pip_layout
    cache_key = (state.room_id, state.version, layout.value)
    cached = _MP4_CACHE.get(cache_key)
    if cached:
        return cached

    if state.enemy_decks:
        # Render up to 4 decks, 10 seconds per deck -> 40s MP4 for 4 CW decks
        deck_count = min(4, len(state.enemy_decks))
        frames = await asyncio.gather(
            *(render_pip_frame(state, layout, deck_index=i) for i in range(deck_count))
        )
        mp4_bytes = await asyncio.to_thread(_encode_slides_mp4_sync, list(frames), SECONDS_PER_DECK)
    else:
        frame = await render_pip_frame(state, layout, deck_index=None)
        mp4_bytes = await asyncio.to_thread(_encode_slides_mp4_sync, [frame], 2)

    if len(_MP4_CACHE) > 24:
        _MP4_CACHE.pop(next(iter(_MP4_CACHE)), None)
    _MP4_CACHE[cache_key] = mp4_bytes
    return mp4_bytes
