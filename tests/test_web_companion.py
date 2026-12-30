from __future__ import annotations

import io
import tempfile
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from PIL import Image

from app.deck_parser import extract_strict_war_decks, parse_cards_array
from app.fuzzy_matcher import find_best_pol_leaderboard_match, rank_clans
from app.gemini_client import parse_scan_json
from app.main import app, gemini_client, store, supercell_client
from app.models import (
    CachedPlayerEntry,
    CardForm,
    ClanCandidate,
    ClanMemberMatch,
    DeckInfo,
    GameMode,
    GeminiScanResult,
    PlayerProfile,
    PolLeaderboardEntry,
    format_battle_age,
)
from app.player_cache import PlayerCache


def _card_json(
    cid: int,
    name: str,
    elixir: int = 3,
    evo_level: int = 0,
    rarity: str = "common",
    evo_url: str | None = None,
    hero_url: str | None = None,
) -> dict:
    icons = {"medium": f"https://api-assets.clashroyale.com/cards/300/{cid}.png"}
    if evo_url:
        icons["evolutionMedium"] = evo_url
    if hero_url:
        icons["heroMedium"] = hero_url
    return {
        "id": cid,
        "name": name,
        "level": 14,
        "maxLevel": 14,
        "evolutionLevel": evo_level,
        "rarity": rarity,
        "elixirCost": elixir,
        "iconUrls": icons,
    }


def _sample_deck(prefix: str, start_id: int, battle_time: str = "20261228T214000.000Z") -> DeckInfo:
    names = ["Knight", "Archers", "Fireball", "Zap", "Giant", "Musketeer", "Cannon", "Skeletons"]
    cards = parse_cards_array([_card_json(start_id + i, n) for i, n in enumerate(names)])
    return DeckInfo(
        id=f"{prefix}-{start_id}",
        cards=cards,
        avg_elixir=3.1,
        win_condition="Giant",
        source_label="Путь легенд",
        battle_time=battle_time,
        battle_age="3м назад",
    )


def test_ocr_json_detected_mode_and_name_hidden():
    parsed = parse_scan_json(
        """```json
        {"opponent_name":"Mohamed Light","clan_name":"","trophies":null,"league_medals":2850,"name_hidden":false,"detected_mode":"league"}
        ```""",
        "gemini-2.5-flash-lite",
    )
    assert parsed.opponent_name == "Mohamed Light"
    assert parsed.league_medals == 2850
    assert parsed.detected_mode == "league"
    assert GameMode.from_detected_mode(parsed.detected_mode) == GameMode.PATH_OF_LEGEND

    hidden = parse_scan_json(
        '{"opponent_name":"","clan_name":"","trophies":null,"league_medals":null,"name_hidden":true,"detected_mode":"league"}',
        "gemini-2.5-flash-lite",
    )
    assert hidden.name_hidden is True


def test_two_wave_ranking_pol_medals_player_cache_and_battle_age():
    clans = [
        ClanCandidate(tag="#TINY", name="Nova", members_count=4, clan_score=88000),
        ClanCandidate(tag="#LOW", name="Nova", members_count=46, clan_score=45000),
        ClanCandidate(tag="#TOP", name="Nova", members_count=49, clan_score=82000),
        ClanCandidate(tag="#SIM", name="Nova Esports", members_count=50, clan_score=90000),
    ]
    ranked = rank_clans("Nova", clans, limit=10, min_members=10)
    assert [c.tag for c in ranked] == ["#TOP", "#LOW", "#SIM"]

    pol_entries = [
        PolLeaderboardEntry(tag="#OUT", name="Mohamed Light", elo_rating=2980),
        PolLeaderboardEntry(tag="#HIT", name="Mohamed L1ght", elo_rating=2870, clan_name="Tribe"),
    ]
    hit = find_best_pol_leaderboard_match("Mohamed Light", 2850, pol_entries, medal_tolerance=60)
    assert hit is not None and hit.tag == "#HIT"

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        pc = PlayerCache(db_path=tmp.name)
        pc.upsert(CachedPlayerEntry(tag="#P9", name="Ian77", clan_name="Tribe", trophies=9000, league_medals=2700))
        cands = pc.find_candidates("Ian77", "", None, 2710)
        assert len(cands) == 1 and cands[0].tag == "#P9"

    now_sec = 1798494180.0  # 2026-12-28T21:43:00Z
    assert format_battle_age("20261228T214000.000Z", now_sec=now_sec) == "3м назад"


def test_strict_32_war_cards_and_evo_hero():
    d1 = [
        _card_json(1, "Knight", evo_level=1, evo_url="https://api-assets.clashroyale.com/evo1.png"),
        _card_json(2, "Wizard", evo_level=2, hero_url="https://api-assets.clashroyale.com/hero2.png"),
        *[_card_json(i, f"C{i}") for i in range(3, 9)],
    ]
    d_dup = [_card_json(1, "Knight"), *[_card_json(i, f"C{i}") for i in range(20, 27)]]
    decks = extract_strict_war_decks(
        [
            {"type": "riverRacePvP", "battleTime": "20261228T210000.000Z", "team": [{"cards": d1}]},
            {"type": "riverRacePvP", "battleTime": "20261228T200000.000Z", "team": [{"cards": d_dup}]},
        ]
    )
    assert len(decks) == 1
    assert decks[0].cards[0].card_form == CardForm.EVOLUTION
    assert decks[0].cards[1].card_form == CardForm.HERO


def test_scan_auto_mode_name_hidden_room_ui_and_pip_mp4(monkeypatch):
    monkeypatch.setenv("SUPERCELL_API_TOKEN", "env-sc-token")
    monkeypatch.setenv("GEMINI_API_KEY", "env-gm-key")
    monkeypatch.setenv("ALLOW_SERVER_GEMINI_KEY", "false")
    client = TestClient(app)

    img = Image.new("RGB", (900, 1800), color=(15, 25, 45))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # 0) Without user Gemini key and ALLOW_SERVER_GEMINI_KEY=false -> 400 with Russian prompt
    r_no_key = client.post("/api/scan?room=nokeyroom", content=png_bytes, headers={"Content-Type": "image/png"})
    assert r_no_key.status_code == 400
    assert "Укажите свой Gemini API Key" in r_no_key.json()["detail"]
    store._rooms.pop("nokeyroom", None)

    # 1) Hidden name branch with X-Gemini-Api-Key header -> immediate "Ник скрыт режимом"
    monkeypatch.setattr(
        gemini_client,
        "scan_top_bar",
        AsyncMock(
            return_value=GeminiScanResult(
                opponent_name="",
                clan_name="",
                name_hidden=True,
                detected_mode="league",
                model_used="gemini-2.5-flash-lite",
            )
        ),
    )
    r_hid = client.post(
        "/api/scan?room=iosroom",
        content=png_bytes,
        headers={"Content-Type": "image/png", "X-Gemini-Api-Key": "user-key-123"},
    )
    assert r_hid.status_code == 200
    assert r_hid.json()["status"] == "Ник скрыт режимом"
    assert r_hid.json()["state"]["is_name_hidden"] is True

    # 2) Normal scan with ?gemini_key= query param + 4 CW decks -> generates 40s MP4 (10s/deck)
    monkeypatch.setattr(
        gemini_client,
        "scan_top_bar",
        AsyncMock(
            return_value=GeminiScanResult(
                opponent_name="Morten",
                clan_name="",
                league_medals=2900,
                name_hidden=False,
                detected_mode="league",
                model_used="gemini-2.5-flash-lite",
            )
        ),
    )
    monkeypatch.setattr(
        supercell_client,
        "find_opponent_cascade",
        AsyncMock(
            return_value={
                "status": "found",
                "match": ClanMemberMatch(
                    tag="#MORTEN", name="Morten", trophies=2900, clan_name="Без клана (PoL)", clan_tag="", match_score=0.96
                ),
                "profile": PlayerProfile(tag="#MORTEN", name="Morten", trophies=9000),
                "decks": [
                    _sample_deck("e1", 100),
                    _sample_deck("e2", 200),
                    _sample_deck("e3", 300),
                    _sample_deck("e4", 400),
                ],
                "last_battle_time": "20261228T214000.000Z",
                "search_source": "Лидерборд PoL",
            }
        ),
    )
    monkeypatch.setattr(
        supercell_client,
        "fetch_player_with_decks",
        AsyncMock(
            return_value=(
                PlayerProfile(tag="#ME", name="MyAcc", trophies=9000),
                [_sample_deck("m", 500), _sample_deck("m", 600)],
            )
        ),
    )

    r_ok = client.post(
        "/api/scan?room=iosroom&my_tag=%23ME&gemini_key=user-key-456",
        content=png_bytes,
        headers={"Content-Type": "image/png"},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["effective_mode"] == "PATH_OF_LEGEND"
    assert len(data["state"]["enemy_decks"]) == 4

    # 3) 4-deck MP4 PiP endpoint generates valid H.264 MP4 container ("ftyp") with Range (206) & HEAD support
    monkeypatch.setattr("app.pip_media.fetch_icon_bytes", AsyncMock(return_value=None))
    r_mp4 = client.get("/api/room/iosroom/pip.mp4?layout=STRIP_8X1")
    assert r_mp4.status_code == 200
    assert r_mp4.headers["content-type"] == "video/mp4"
    assert r_mp4.headers["accept-ranges"] == "bytes"
    assert b"ftyp" in r_mp4.content[:32]
    total_len = len(r_mp4.content)

    r_head = client.head("/api/room/iosroom/pip.mp4?layout=STRIP_8X1")
    assert r_head.status_code == 200
    assert r_head.headers["accept-ranges"] == "bytes"
    assert int(r_head.headers["content-length"]) == total_len

    r_range = client.get("/api/room/iosroom/pip.mp4?layout=STRIP_8X1", headers={"Range": "bytes=0-1"})
    assert r_range.status_code == 206
    assert r_range.headers["content-type"] == "video/mp4"
    assert r_range.headers["accept-ranges"] == "bytes"
    assert r_range.headers["content-range"] == f"bytes 0-1/{total_len}"
    assert len(r_range.content) == 2

    # 4) Room UI has no elixir badges, readyState-safe PiP, preloaded MP4, conditional CW controls, per-user Gemini key
    r_ui = client.get("/room/iosroom")
    assert r_ui.status_code == 200
    assert "el-badge" not in r_ui.text
    assert "MP4 10с/колода" in r_ui.text
    assert "Живой автослайдер" in r_ui.text
    assert "inpGeminiKey" in r_ui.text
    assert "webkitEnterFullscreen" in r_ui.text
    assert "readyState >= 2" in r_ui.text
    assert "canplay" in r_ui.text
    assert "loadedmetadata" in r_ui.text
    assert "Подготовка видео..." in r_ui.text
    assert 'preload="auto"' in r_ui.text
    assert 'id="cwPipModeRow"' in r_ui.text
    assert 'id="btnMp4PipQuick"' in r_ui.text

    store._rooms.pop("iosroom", None)


def test_homoglyphs_clan_variants_and_royaleapi_fallback():
    from app.fuzzy_matcher import build_clan_search_variants, detect_script_tag, normalize_homoglyphs
    from app.supercell_client import (
        extract_tag_from_text,
        parse_royaleapi_search_html,
        pick_best_royaleapi_candidate,
    )

    assert normalize_homoglyphs("Р.Е.К.К.А") == "P.E.K.K.A"
    assert normalize_homoglyphs("ЕLТоritо") == "ELTorito"
    assert normalize_homoglyphs("Русские Волки") == "Русские Волки"
    assert detect_script_tag("Р.Е.К.К.А", "P.E.K.K.A") == "MIX→LAT"
    assert build_clan_search_variants("P.E.K.K.A") == ["P.E.K.K.A", "P.E.K.K.A.", "PEKKA"]

    html = (
        '<a href="/player/999GGG">ELTorito</a><a href="/clan/888GG">Other</a>'
        '<a href="/player/2PP89Q">ELTorito</a><a href="/clan/222GY">P.E.K.K.A</a>'
    )
    cands = parse_royaleapi_search_html(html)
    assert len(cands) == 2
    best = pick_best_royaleapi_candidate("ELTorito", "P.E.K.K.A", cands)
    assert best is not None and best["tag"] == "#2PP89Q"
    assert extract_tag_from_text("https://royaleapi.com/player/2pp89q") == "#2PP89Q"


def test_non_war_fallback_priority_and_strict_war():
    from app.deck_parser import parse_decks_for_mode

    def _battle(btype: str, start_id: int, team_size: int = 1) -> dict:
        cards = [_card_json(start_id + i, f"Card{start_id + i}") for i in range(8)]
        return {
            "type": btype,
            "battleTime": "20261228T210000.000Z",
            "team": [{"cards": cards}] * team_size,
            "opponent": [{"cards": cards}] * team_size,
        }

    profile_deck = _sample_deck("cur", 900)
    profile = PlayerProfile(tag="#TEST", name="Test", trophies=9000, current_deck=profile_deck)

    # 1) Target LADDER missing -> falls back to League first ("из Лиги")
    bl_league_and_chal = [_battle("challenge", 200), _battle("pathOfLegend", 100)]
    d1 = parse_decks_for_mode(bl_league_and_chal, GameMode.LADDER, profile)
    assert len(d1) == 1 and d1[0].source_label == "из Лиги"

    # 2) Target PATH_OF_LEGEND missing -> falls back to Ladder ("из Ладдера")
    bl_ladder_and_chal = [_battle("challenge", 200), _battle("PvP", 300)]
    d2 = parse_decks_for_mode(bl_ladder_and_chal, GameMode.PATH_OF_LEGEND, profile)
    assert len(d2) == 1 and d2[0].source_label == "из Ладдера"

    # 3) Target LADDER missing, only challenge exists -> "из Испытания"
    d3 = parse_decks_for_mode([_battle("grandChallenge", 400)], GameMode.LADDER, profile)
    assert len(d3) == 1 and d3[0].source_label == "из Испытания"

    # 4) Target LADDER missing, only custom 1v1 exists (skipping 2v2) -> "из 1v1"
    d4 = parse_decks_for_mode(
        [_battle("2v2", 500, team_size=2), _battle("casual1v1", 600, team_size=1)],
        GameMode.LADDER,
        profile,
    )
    assert len(d4) == 1 and d4[0].source_label == "из 1v1"

    # 5) Empty battlelog -> falls back to profile currentDeck ("из Профиля")
    d5 = parse_decks_for_mode([], GameMode.PATH_OF_LEGEND, profile)
    assert len(d5) == 1 and d5[0].source_label == "из Профиля"

    # 6) Clan War (WAR) NEVER falls back to League/Ladder/Profile!
    d_war = parse_decks_for_mode([_battle("pathOfLegend", 100), _battle("PvP", 300)], GameMode.WAR, profile)
    assert d_war == []


def test_punctuation_clan_fallback_errors_and_timings():
    import httpx
    from app.fuzzy_matcher import (
        best_nickname_similarity,
        build_clan_prefix_fallback_variants,
        build_nickname_variants,
        strip_edge_punctuation,
    )
    from app.supercell_client import (
        build_royaleapi_search_url,
        format_clan_api_error,
        format_stage_timings,
        pick_best_royaleapi_candidate,
    )

    assert build_nickname_variants("iaagooabee.") == ["iaagooabee.", "iaagooabee", "iaagooabee_"]
    assert strip_edge_punctuation("iaagooabee.") == "iaagooabee"
    assert best_nickname_similarity("iaagooabee.", "iaagooabee_") == 1.0
    assert build_royaleapi_search_url(strip_edge_punctuation("iaagooabee.")).endswith("q=iaagooabee")

    picked = pick_best_royaleapi_candidate(
        "iaagooabee.",
        "kkklan",
        [{"tag": "#2PP89Q", "name": "iaagooabee_", "clan_name": "kkklan"}],
    )
    assert picked is not None and picked["tag"] == "#2PP89Q"

    small_clans = [
        ClanCandidate(tag="#C1", name="kkklan", members_count=4, clan_score=18000),
        ClanCandidate(tag="#C2", name="kkklan 2", members_count=2, clan_score=5000),
    ]
    ranked = rank_clans("kkklan", small_clans, limit=10, min_members=10)
    assert [c.tag for c in ranked] == ["#C1", "#C2"]
    assert build_clan_prefix_fallback_variants("kkklan") == ["kkkla", "kkkl"]

    assert "HTTP 403" in format_clan_api_error(RuntimeError("Supercell /clans HTTP 403: denied"))
    assert format_clan_api_error(httpx.ReadTimeout("timed out")) == "Таймаут кланов"
    assert format_stage_timings(1100, 700, 200) == "OCR 1.1с • Кланы 0.7с • PoL 0.2с"


def test_header_crop_compression_bounds():
    from app.image_processor import JPEG_QUALITY, MAX_TARGET_WIDTH, MIN_TARGET_WIDTH, crop_and_encode_header

    assert MIN_TARGET_WIDTH == 720
    assert MAX_TARGET_WIDTH == 800
    assert JPEG_QUALITY == 72

    big = Image.new("RGB", (1200, 2600), color=(20, 40, 80))
    buf = io.BytesIO()
    big.save(buf, format="PNG")
    out_bytes = crop_and_encode_header(buf.getvalue())
    with Image.open(io.BytesIO(out_bytes)) as res:
        assert res.format == "JPEG"
        assert res.width <= 800
        assert res.width >= 720


def test_gemini_model_priority_cooldown_and_prompt(monkeypatch):
    import asyncio
    import httpx
    from app.gemini_client import GeminiClient, OCR_PROMPT, parse_and_rank_models

    assert "не путай нижнее подчёркивание '_' с точкой '.'" in OCR_PROMPT
    assert "НЕ возвращай кириллические двойники" in OCR_PROMPT

    ranked = parse_and_rank_models(
        {
            "models": [
                {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.7-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
            ]
        }
    )
    assert ranked == [
        "gemini-3.5-flash-lite",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
    ]

    gc = GeminiClient(timeout=8.0, cooldown_sec=300.0)
    calls: list[str] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self) -> dict:
            return self._payload

    async def _fake_get(self, url, params=None, timeout=None):
        return _FakeResp(
            200,
            {
                "models": [
                    {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.7-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
                ]
            },
        )

    async def _fake_post(self, url, params=None, json=None, timeout=None):
        model = url.split("/models/")[1].split(":")[0]
        calls.append(model)
        if model == "gemini-3.5-flash-lite":
            return _FakeResp(429, {"error": {"message": "Quota exceeded"}})
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"opponent_name":"Mamu","clan_name":"RestoDelBarrio","trophies":8500,"league_medals":null,"name_hidden":false,"detected_mode":"ladder"}'
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    # First call hits 429 on 3.5-flash-lite -> marks cooldown and succeeds on 3.7-flash
    r1 = asyncio.run(gc.scan_top_bar("k1", b"frame-1"))
    assert r1.opponent_name == "Mamu"
    assert "gemini-3.7-flash" in r1.model_used
    assert "gemini-3.5-flash-lite: HTTP 429" in r1.model_used
    assert gc.is_model_available("k1", "gemini-3.5-flash-lite") is False

    # Second call with a new frame skips 3.5-flash-lite completely
    calls.clear()
    r2 = asyncio.run(gc.scan_top_bar("k1", b"frame-2"))
    assert r2.model_used == "gemini-3.7-flash"
    assert calls == ["gemini-3.7-flash"]


def test_cyrillic_latin_and_underscore_variants_matching():
    from app.fuzzy_matcher import (
        best_nickname_similarity,
        build_latin_fallback_queries,
        build_nickname_variants,
        is_confident_wave1_match,
        normalize_clan_name,
    )

    assert "iaagooabee." in build_nickname_variants("iaagooabee_")
    assert "iaagooabee" in build_nickname_variants("iaagooabee_")
    assert build_latin_fallback_queries("Мами") == ["Mamu", "Mami"]
    assert build_latin_fallback_queries("Волки") == []
    assert best_nickname_similarity("Мами", "Mamu") == 1.0
    assert best_nickname_similarity("Mamu", "Мами") == 1.0
    assert best_nickname_similarity("Мами", "Mami") == 1.0
    assert normalize_clan_name("Aka tsuki!") == "akatsuki"

    assert is_confident_wave1_match(
        "Мами",
        8500,
        ClanMemberMatch(
            tag="#1",
            name="Mamu",
            trophies=8520,
            clan_name="RestoDelBarrio",
            clan_tag="#C1",
            match_score=1.0,
        ),
    )

    pol_hit = find_best_pol_leaderboard_match(
        "Мами",
        1800,
        [PolLeaderboardEntry(tag="#POL1", name="Mamu", elo_rating=1805, clan_name="RestoDelBarrio")],
    )
    assert pol_hit is not None and pol_hit.tag == "#POL1"

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        pc = PlayerCache(db_path=tmp.name)
        pc.upsert(CachedPlayerEntry(tag="#M1", name="Mamu", clan_name="Resto Del Barrio", trophies=8500))
        cands = pc.find_candidates("Мами", "RestoDelBarrio", 8500, None)
        assert len(cands) == 1 and cands[0].tag == "#M1"


def test_popular_clans_wave2_min_members_fallback_and_transparent_errors(monkeypatch):
    import asyncio
    from app.supercell_client import SupercellClient

    sc = SupercellClient()
    seen_calls: list[tuple[str, int, int | None]] = []

    async def _fake_search_clans(client, base_url, token, clan_name, limit, min_members=None):
        seen_calls.append((clan_name, limit, min_members))
        if limit == 20:
            return [
                ClanCandidate(tag=f"#C{i}", name="Akatsuki", members_count=30 + (i % 10), clan_score=50000 - i * 100)
                for i in range(12)
            ]
        # Wave 2: return [] when min_members=15 so fallback to unfiltered request is exercised
        if min_members == 15:
            return []
        return [ClanCandidate(tag="#C99", name="Akatsuki", members_count=4, clan_score=12000)]

    async def _fake_members(client, base_url, token, clan, opponent_name, target_trophies):
        return []

    async def _fake_rapi(client, opponent_name):
        return [], False

    monkeypatch.setattr(sc, "_search_clans", _fake_search_clans)
    monkeypatch.setattr(sc, "_get_clan_members_scored", _fake_members)
    monkeypatch.setattr(sc, "_search_royaleapi_by_name", _fake_rapi)

    res_pop = asyncio.run(
        sc.find_opponent_cascade(
            "https://proxy.royaleapi.dev/v1",
            "tok",
            GeminiScanResult(opponent_name="Мами", clan_name="Akatsuki", model_used="gemini-3.5-flash-lite"),
            GameMode.LADDER,
            ocr_duration_ms=1400,
        )
    )
    assert res_pop["status"] == "not_found_in_clans"
    assert ("Akatsuki", 50, 15) in seen_calls
    assert ("Akatsuki", 50, None) in seen_calls
    assert res_pop["royale_api_url"].endswith("q=Mamu")
    assert "gemini-3.5-flash-lite" in res_pop["timings"]
    assert "Кланы" in res_pop["timings"]
    assert "проверено 11" in res_pop["timings"]

    # Transparent HTTP 403 error (never swallowed)
    async def _fake_403(client, base_url, token, clan_name, limit, min_members=None):
        raise RuntimeError("Supercell /clans HTTP 403: accessDenied")

    monkeypatch.setattr(sc, "_search_clans", _fake_403)
    res_err = asyncio.run(
        sc.find_opponent_cascade(
            "https://proxy.royaleapi.dev/v1",
            "tok",
            GeminiScanResult(opponent_name="TestPlayer", clan_name="SomeClan", model_used="gemini-3.5-flash-lite"),
            GameMode.LADDER,
            ocr_duration_ms=900,
        )
    )
    assert res_err["status"] == "not_found_in_clans"
    assert "Ошибка API: HTTP 403" in res_err["reason"]
    assert "проверено 0" in res_err["timings"]
    assert "gemini-3.5-flash-lite" in res_err["timings"]


def test_format_stage_timings_with_model_and_clans_count():
    from app.supercell_client import format_stage_timings

    assert (
        format_stage_timings(1400, 800, 200, ocr_model="gemini-3.5-flash-lite", clans_checked=12)
        == "OCR 1.4с [gemini-3.5-flash-lite] • Кланы 0.8с (проверено 12) • PoL 0.2с"
    )
    assert "0 игроков" in format_stage_timings(royaleapi_ms=2500, royaleapi_found=0)
    assert "найдено 18, совпал 0" in format_stage_timings(royaleapi_ms=2500, royaleapi_found=18)
    assert "PoL пропущен (<2000)" in format_stage_timings(
        ocr_ms=1400, cache_ms=0, pol_skipped_reason="<2000"
    )


def test_clanless_low_medals_skips_pol_and_uses_cache_and_royaleapi(monkeypatch):
    import asyncio
    from app.fuzzy_matcher import is_explicit_no_clan
    from app.supercell_client import (
        SupercellClient,
        filter_clanless_exact_candidates,
        pick_best_verified_clanless_candidate,
    )

    assert is_explicit_no_clan("") is True
    assert is_explicit_no_clan("No Clan") is True
    assert is_explicit_no_clan("Без клана") is True
    assert is_explicit_no_clan("Akatsuki") is False

    # 1) Multiple clanless namesakes disambiguation by mode + trophies + battleTime
    cands = [
        {"tag": "#WITHCLAN", "name": "SoloPlayer", "clan_name": "SomeClan"},
        {"tag": "#NOCLAN1", "name": "SoloPlayer", "clan_name": ""},
        {"tag": "#NOCLAN2", "name": "SoloPlayer", "clan_name": "No Clan"},
    ]
    clanless = filter_clanless_exact_candidates("SoloPlayer", cands)
    assert [c["tag"] for c in clanless] == ["#NOCLAN1", "#NOCLAN2"]

    cards = [_card_json(i, f"C{i}") for i in range(1, 9)]
    bl_pol = [{"type": "pathOfLegend", "battleTime": "20261230T100000.000Z", "team": [{"cards": cards}]}]
    bl_pvp = [{"type": "PvP", "battleTime": "20261230T090000.000Z", "team": [{"cards": cards}]}]
    best_v = pick_best_verified_clanless_candidate(
        [
            (cands[1], PlayerProfile(tag="#NOCLAN1", name="SoloPlayer", trophies=7120), bl_pol),
            (cands[2], PlayerProfile(tag="#NOCLAN2", name="SoloPlayer", trophies=8500), bl_pvp),
        ],
        GameMode.PATH_OF_LEGEND,
        7100,
    )
    assert best_v is not None and best_v.tag == "#NOCLAN1"

    # 2) Clanless + low medals (<2000): skips clan bridge & PoL, falls through to RoyaleAPI, caches candidate
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        pc = PlayerCache(db_path=tmp.name)
        sc = SupercellClient(player_cache=pc)
        pol_called = False
        clans_called = False

        async def _fail_pol(*args, **kwargs):
            nonlocal pol_called
            pol_called = True
            return []

        async def _fail_clans(*args, **kwargs):
            nonlocal clans_called
            clans_called = True
            return []

        async def _fake_rapi(client, opponent_name):
            assert opponent_name == "Mamu"
            return (
                [
                    {"tag": "#CLANNED", "name": "Mamu", "clan_name": "SomeClan"},
                    {"tag": "#SOLO1", "name": "Mamu", "clan_name": "No Clan"},
                ],
                False,
            )

        async def _fake_build_found(client, base_url, token, match, mode, league_medals, source):
            profile = PlayerProfile(tag=match.tag, name=match.name, trophies=7200)
            pc.upsert(
                CachedPlayerEntry(
                    tag=profile.tag,
                    name=profile.name,
                    clan_name="",
                    trophies=profile.trophies,
                    league_medals=league_medals,
                )
            )
            return {
                "status": "found",
                "match": match,
                "profile": profile,
                "decks": [_sample_deck("d", 1)],
                "last_battle_time": "20261230T100000.000Z",
                "search_source": source,
            }

        monkeypatch.setattr(sc, "_get_or_fetch_pol_leaderboard_non_blocking", _fail_pol)
        monkeypatch.setattr(sc, "_search_clans", _fail_clans)
        monkeypatch.setattr(sc, "_search_royaleapi_by_name", _fake_rapi)
        monkeypatch.setattr(sc, "_build_found", _fake_build_found)

        res = asyncio.run(
            sc.find_opponent_cascade(
                "https://proxy.royaleapi.dev/v1",
                "tok",
                GeminiScanResult(
                    opponent_name="Мами",
                    clan_name="No Clan",
                    league_medals=1500,
                    model_used="gemini-3.5-flash-lite",
                ),
                GameMode.PATH_OF_LEGEND,
                ocr_duration_ms=1400,
            )
        )
        assert res["status"] == "found"
        assert res["match"].tag == "#SOLO1"
        assert pol_called is False
        assert clans_called is False
        assert "PoL пропущен (<2000)" in res["timings"]
        assert "Кэш" in res["timings"]
        assert pc.find_candidates("Мами", "", None, 1500)[0].tag == "#SOLO1"

        # 3) When RoyaleAPI is blocked and cache is empty -> transparent clanless status + Latinized URL
        pc2 = PlayerCache(db_path=tmp.name + ".empty")
        sc2 = SupercellClient(player_cache=pc2)

        async def _blocked_rapi(client, opponent_name):
            return [], True

        monkeypatch.setattr(sc2, "_get_or_fetch_pol_leaderboard_non_blocking", _fail_pol)
        monkeypatch.setattr(sc2, "_search_clans", _fail_clans)
        monkeypatch.setattr(sc2, "_search_royaleapi_by_name", _blocked_rapi)
        monkeypatch.setattr(sc2, "_build_found", _fake_build_found)

        res_nf = asyncio.run(
            sc2.find_opponent_cascade(
                "https://proxy.royaleapi.dev/v1",
                "tok",
                GeminiScanResult(
                    opponent_name="Мами",
                    clan_name="Без клана",
                    league_medals=1400,
                    model_used="gemini-3.5-flash-lite",
                ),
                GameMode.PATH_OF_LEGEND,
                ocr_duration_ms=1200,
            )
        )
        assert res_nf["status"] == "not_found_in_clans"
        assert "Без клана • PoL пропущен (низкий рейтинг) • в кэше не найден" in res_nf["reason"]
        assert res_nf["royale_api_url"].endswith("q=Mamu")
        assert "PoL пропущен (<2000)" in res_nf["timings"]

        # 4) Manual #tag lookup caches player and clears dedup cache -> next scan finds from cache
        sc2.player_cache.upsert(
            CachedPlayerEntry(tag="#MANUAL1", name="Mamu", clan_name="", trophies=7200, league_medals=1400)
        )
        sc2.clear_dedup_cache()
        res_cached = asyncio.run(
            sc2.find_opponent_cascade(
                "https://proxy.royaleapi.dev/v1",
                "tok",
                GeminiScanResult(
                    opponent_name="Мами",
                    clan_name="Без клана",
                    league_medals=1400,
                    model_used="gemini-3.5-flash-lite",
                ),
                GameMode.PATH_OF_LEGEND,
                ocr_duration_ms=1000,
            )
        )
        assert res_cached["status"] == "found"
        assert res_cached["match"].tag == "#MANUAL1"
        assert res_cached["search_source"] == "Кэш игроков"



