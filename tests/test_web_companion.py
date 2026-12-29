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

