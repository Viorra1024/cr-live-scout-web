from __future__ import annotations

import io
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from PIL import Image

from app.deck_parser import extract_strict_war_decks, parse_cards_array
from app.fuzzy_matcher import find_best_member_match, rank_clans, score_player_match
from app.image_processor import crop_and_encode_header
from app.main import app, gemini_client, store, supercell_client
from app.matchup_analyzer import compute_my_deck_win_chances
from app.models import (
    CardForm,
    CardInfo,
    ClanCandidate,
    ClanMemberMatch,
    DeckDuelStatus,
    DeckInfo,
    GeminiScanResult,
    PlayerProfile,
)


def _make_card_json(
    cid: int,
    name: str,
    elixir: int = 3,
    evo_level: int = 0,
    rarity: str = "common",
    evo_url: str | None = None,
    hero_url: str | None = None,
) -> dict:
    icons = {"medium": f"https://cdn.example/{cid}.png"}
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


def _make_deck(prefix: str, start_id: int) -> DeckInfo:
    names = ["Knight", "Archers", "Fireball", "Zap", "Giant", "Musketeer", "Cannon", "Skeletons"]
    cards = parse_cards_array([_make_card_json(start_id + i, n) for i, n in enumerate(names)])
    return DeckInfo(
        id=f"{prefix}-{start_id}",
        cards=cards,
        avg_elixir=3.1,
        win_condition="Giant",
        source_label="КВ Дуэль",
    )


def test_strict_32_card_rule_and_evo_hero_detection():
    # Duel with 2 unique war decks + 1 overlapping deck + 1 ladder battle (must be ignored)
    d1 = [
        _make_card_json(1, "Knight", evo_level=1, evo_url="https://cdn/evo1.png"),
        _make_card_json(2, "Little Prince", evo_level=2, rarity="champion", hero_url="https://cdn/hero2.png"),
        *[_make_card_json(i, f"Card{i}") for i in range(3, 9)],
    ]
    d2 = [_make_card_json(i, f"Card{i}") for i in range(11, 19)]
    # Overlaps card id 1 from d1 -> must be rejected
    d_overlap = [_make_card_json(1, "Knight"), *[_make_card_json(i, f"Card{i}") for i in range(21, 28)]]
    d_ladder = [_make_card_json(i, f"Ladder{i}") for i in range(31, 39)]

    battlelog = [
        {"type": "PvP", "team": [{"cards": d_ladder}]},
        {"type": "riverRaceDuel", "battleTime": "20261228T100000.000Z", "team": [{"rounds": [{"cards": d1}, {"cards": d2}]}]},
        {"type": "riverRacePvP", "battleTime": "20261228T090000.000Z", "team": [{"cards": d_overlap}]},
    ]
    decks = extract_strict_war_decks(battlelog)
    assert len(decks) == 2
    assert decks[0].cards[0].card_form == CardForm.EVOLUTION
    assert decks[0].cards[0].effective_icon_url == "https://cdn/evo1.png"
    assert decks[0].cards[1].card_form == CardForm.HERO
    assert decks[0].cards[1].effective_icon_url == "https://cdn/hero2.png"


def test_fuzzy_matcher_and_win_chances_exclude_used():
    clans = [
        ClanCandidate(tag="#1", name="Alpha Wolves", members_count=48, clan_score=50000),
        ClanCandidate(tag="#2", name="Random", members_count=50, clan_score=60000),
    ]
    ranked = rank_clans("Alpha Wolv", clans)
    assert ranked[0].tag == "#1"

    score = score_player_match("ShadowKing", 8500, "ShadowKlng", 8490, 0.95)
    best = find_best_member_match(
        "ShadowKing",
        8500,
        [ClanMemberMatch(tag="#P1", name="ShadowKlng", trophies=8490, clan_name="Alpha Wolves", clan_tag="#1", match_score=score)],
    )
    assert best is not None and best.tag == "#P1"

    mine = [_make_deck("m", 100), _make_deck("m", 200), _make_deck("m", 300), _make_deck("m", 400)]
    chances = compute_my_deck_win_chances(mine, {1: DeckDuelStatus.USED}, _make_deck("e", 500))
    assert [c.deck_index for c in chances] == [0, 2, 3]


def test_image_processor_crops_top_32_percent():
    img = Image.new("RGB", (1170, 2532), color=(20, 40, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    out_bytes = crop_and_encode_header(buf.getvalue())
    with Image.open(io.BytesIO(out_bytes)) as cropped:
        assert cropped.format == "JPEG"
        assert cropped.width == 1170
        assert 790 <= cropped.height <= 820


def test_api_scan_and_room_flow(monkeypatch):
    client = TestClient(app)

    # Create sample screenshot bytes
    img = Image.new("RGB", (800, 1600), color=(10, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    enemy_decks = [_make_deck("e", 1000), _make_deck("e", 2000)]
    my_decks = [_make_deck("m", 3000), _make_deck("m", 4000)]

    monkeypatch.setattr(
        gemini_client,
        "scan_top_bar",
        AsyncMock(
            return_value=GeminiScanResult(
                opponent_name="TestEnemy",
                clan_name="TestClan",
                opponent_trophies=8200,
                model_used="gemini-2.5-flash-lite",
            )
        ),
    )
    monkeypatch.setattr(
        supercell_client,
        "find_opponent_by_clan_bridge",
        AsyncMock(
            return_value={
                "found": True,
                "match": ClanMemberMatch(
                    tag="#ENEMY",
                    name="TestEnemy",
                    trophies=8200,
                    clan_name="TestClan",
                    clan_tag="#CLAN",
                    match_score=0.98,
                ),
                "profile": PlayerProfile(tag="#ENEMY", name="TestEnemy", trophies=8200, clan_name="TestClan"),
                "decks": enemy_decks,
            }
        ),
    )
    monkeypatch.setattr(
        supercell_client,
        "fetch_player_with_decks",
        AsyncMock(return_value=(PlayerProfile(tag="#ME", name="Hero"), my_decks)),
    )

    # Configure room
    r_cfg = client.post(
        "/api/rooms/testroom/config",
        json={
            "player_tag": "#ME",
            "game_mode": "WAR",
            "show_my_war_win_pct": True,
            "supercell_token": "fake-sc",
            "gemini_api_key": "fake-gm",
        },
    )
    assert r_cfg.status_code == 200
    assert len(r_cfg.json()["my_decks"]) == 2

    # Raw binary upload (simulating iOS Shortcuts "Request Body: File")
    r_scan = client.post(
        "/api/scan?room=testroom",
        content=png_bytes,
        headers={"Content-Type": "image/png"},
    )
    assert r_scan.status_code == 200
    body = r_scan.json()
    assert body["ok"] is True
    assert body["is_bot"] is False
    assert len(body["state"]["enemy_decks"]) == 2
    assert "0" in body["state"]["per_enemy_my_win_chances"] or 0 in body["state"]["per_enemy_my_win_chances"]

    # Mark enemy deck 0 as USED ("Сыграна") and my deck 0 as USED
    r_st1 = client.post("/api/rooms/testroom/decks/enemy/0/status", json={"status": "USED"})
    assert r_st1.status_code == 200
    assert r_st1.json()["enemy_deck_statuses"]["0"] == "USED"

    r_st2 = client.post("/api/rooms/testroom/decks/my/0/status", json={"status": "USED"})
    assert r_st2.status_code == 200
    chances_for_e1 = r_st2.json()["per_enemy_my_win_chances"]["1"]
    assert [c["deck_index"] for c in chances_for_e1] == [1]

    # Room HTML page renders
    r_html = client.get("/room/testroom")
    assert r_html.status_code == 200
    assert "CR Live Scout" in r_html.text

    # Cleanup room from store
    store._rooms.pop("testroom", None)
