from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import re
from typing import Optional

from pydantic import BaseModel, Field


class GameMode(str, Enum):
    WAR = "WAR"
    LADDER = "LADDER"
    PATH_OF_LEGEND = "PATH_OF_LEGEND"
    TOURNAMENT = "TOURNAMENT"
    CHALLENGE = "CHALLENGE"

    @property
    def title(self) -> str:
        return {
            GameMode.WAR: "Клановые войны (Дуэли и 1v1)",
            GameMode.LADDER: "Трофейная дорога",
            GameMode.PATH_OF_LEGEND: "Путь легенд",
            GameMode.TOURNAMENT: "Турнир",
            GameMode.CHALLENGE: "Испытания",
        }[self]

    @property
    def short_title(self) -> str:
        return {
            GameMode.WAR: "КВ / Дуэли",
            GameMode.LADDER: "Ладдер",
            GameMode.PATH_OF_LEGEND: "Путь легенд",
            GameMode.TOURNAMENT: "Турнир",
            GameMode.CHALLENGE: "Испытания",
        }[self]

    @staticmethod
    def from_detected_mode(raw: Optional[str]) -> Optional["GameMode"]:
        if not raw:
            return None
        low = raw.strip().lower()
        mapping = {
            "league": GameMode.PATH_OF_LEGEND,
            "path_of_legend": GameMode.PATH_OF_LEGEND,
            "pathoflegend": GameMode.PATH_OF_LEGEND,
            "pol": GameMode.PATH_OF_LEGEND,
            "ladder": GameMode.LADDER,
            "trophy_road": GameMode.LADDER,
            "clan_war": GameMode.WAR,
            "clanwar": GameMode.WAR,
            "war": GameMode.WAR,
            "duel": GameMode.WAR,
            "tournament": GameMode.TOURNAMENT,
            "challenge": GameMode.CHALLENGE,
        }
        return mapping.get(low)


class CardForm(str, Enum):
    NORMAL = "NORMAL"
    EVOLUTION = "EVOLUTION"
    HERO = "HERO"
    CHAMPION = "CHAMPION"


class DeckDuelStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    ACTIVE = "ACTIVE"
    USED = "USED"


class PipLayoutMode(str, Enum):
    STRIP_8X1 = "STRIP_8X1"  # ~960x180 thin top strip
    GRID_4X2 = "GRID_4X2"    # ~640x320 4x2 grid


class CardInfo(BaseModel):
    id: int
    name: str
    level: int = 11
    max_level: int = 14
    evolution_level: int = 0
    max_evolution_level: int = 0
    rarity: str = ""
    elixir_cost: int = 4
    icon_url: str = ""
    evo_icon_url: Optional[str] = None
    hero_icon_url: Optional[str] = None
    slot_index: int = 0
    card_form: CardForm = CardForm.NORMAL
    effective_icon_url: str = ""
    normalized_level: int = 11

    @staticmethod
    def resolve_form(
        evolution_level: int,
        rarity: str,
        evo_icon_url: Optional[str],
        hero_icon_url: Optional[str],
        slot_index: int,
    ) -> CardForm:
        has_evo_bit = (evolution_level & 1) != 0
        has_hero_bit = (evolution_level & 2) != 0
        if has_hero_bit and not has_evo_bit:
            return CardForm.HERO
        if has_evo_bit and not has_hero_bit:
            if not evo_icon_url and hero_icon_url:
                return CardForm.HERO
            return CardForm.EVOLUTION
        if has_evo_bit and has_hero_bit:
            if slot_index == 0 and evo_icon_url:
                return CardForm.EVOLUTION
            if hero_icon_url:
                return CardForm.HERO
            return CardForm.EVOLUTION
        if rarity.lower() == "champion":
            return CardForm.CHAMPION
        return CardForm.NORMAL

    @staticmethod
    def resolve_effective_icon(
        form: CardForm,
        icon_url: str,
        evo_icon_url: Optional[str],
        hero_icon_url: Optional[str],
    ) -> str:
        if form == CardForm.EVOLUTION:
            return evo_icon_url or icon_url
        if form == CardForm.HERO:
            return hero_icon_url or evo_icon_url or icon_url
        if form == CardForm.CHAMPION:
            return hero_icon_url or icon_url
        return icon_url


class DeckInfo(BaseModel):
    id: str
    cards: list[CardInfo]
    avg_elixir: float
    win_condition: str
    source_label: str
    battle_time: Optional[str] = None
    battle_age: Optional[str] = None


class PlayerProfile(BaseModel):
    tag: str
    name: str
    trophies: int = 0
    best_trophies: int = 0
    clan_name: Optional[str] = None
    clan_tag: Optional[str] = None
    current_deck: Optional[DeckInfo] = None


class ClanCandidate(BaseModel):
    tag: str
    name: str
    members_count: int
    clan_score: int = 0
    similarity_score: float = 0.0


class ClanMemberMatch(BaseModel):
    tag: str
    name: str
    trophies: int = 0
    clan_name: str
    clan_tag: str
    match_score: float


class PolLeaderboardEntry(BaseModel):
    tag: str
    name: str
    elo_rating: int
    clan_name: str = ""
    clan_tag: str = ""


class CachedPlayerEntry(BaseModel):
    tag: str
    name: str
    clan_name: str = ""
    clan_tag: str = ""
    trophies: int = 0
    league_medals: Optional[int] = None
    updated_at_ms: int = 0


class GeminiScanResult(BaseModel):
    opponent_name: str = ""
    clan_name: str = ""
    trophies: Optional[int] = None
    league_medals: Optional[int] = None
    name_hidden: bool = False
    detected_mode: Optional[str] = None
    model_used: str = ""
    raw_response: str = ""


class MatchupAnalysis(BaseModel):
    win_chance_percent: int
    verdict: str
    tank_defense_hint: str
    air_defense_hint: str
    anti_spam_hint: str
    building_hint: str
    elixir_cycle_hint: str


class MyDeckWinChance(BaseModel):
    deck_index: int
    win_chance_percent: int


class DuelRecommendation(BaseModel):
    recommended_my_deck_index: int
    avg_win_chance: float
    worst_win_chance: int
    safety_score: float


class RoomConfig(BaseModel):
    player_tag: str = ""
    fallback_game_mode: GameMode = GameMode.WAR
    auto_detect_mode: bool = True
    show_my_war_win_pct: bool = True
    pip_layout: PipLayoutMode = PipLayoutMode.STRIP_8X1
    sound_on_scan: bool = False
    supercell_base_url: str = "https://proxy.royaleapi.dev/v1"
    has_supercell_token: bool = False
    has_gemini_key: bool = False


class RoomConfigUpdate(BaseModel):
    player_tag: Optional[str] = None
    fallback_game_mode: Optional[GameMode] = None
    auto_detect_mode: Optional[bool] = None
    show_my_war_win_pct: Optional[bool] = None
    pip_layout: Optional[PipLayoutMode] = None
    sound_on_scan: Optional[bool] = None
    supercell_base_url: Optional[str] = None
    supercell_token: Optional[str] = None
    gemini_api_key: Optional[str] = None


class RoomStatePublic(BaseModel):
    room_id: str
    version: int = 1
    scan_seq: int = 0
    updated_at: float
    config: RoomConfig
    effective_mode: GameMode = GameMode.WAR
    effective_mode_title: str = "КВ / Дуэли"
    detected_mode_raw: Optional[str] = None
    is_scanning: bool = False
    is_name_hidden: bool = False
    is_not_found_in_clans: bool = False
    is_suspected_bot: bool = False
    status_message: str = "Жду скан"
    error_message: Optional[str] = None
    bot_message: Optional[str] = None
    search_diagnostic: Optional[str] = None
    royale_api_url: Optional[str] = None
    last_scan_result: Optional[GeminiScanResult] = None
    last_scan_duration_ms: Optional[int] = None
    enemy_last_battle_age: Optional[str] = None
    enemy_search_source: Optional[str] = None
    my_profile: Optional[PlayerProfile] = None
    my_decks: list[DeckInfo] = Field(default_factory=list)
    my_decks_from_cache: bool = False
    my_deck_statuses: dict[int, DeckDuelStatus] = Field(default_factory=dict)
    enemy_match: Optional[ClanMemberMatch] = None
    enemy_profile: Optional[PlayerProfile] = None
    enemy_decks: list[DeckInfo] = Field(default_factory=list)
    enemy_deck_statuses: dict[int, DeckDuelStatus] = Field(default_factory=dict)
    active_enemy_deck_index: int = 0
    active_matchup: Optional[MatchupAnalysis] = None
    duel_recommendation: Optional[DuelRecommendation] = None
    per_enemy_my_win_chances: dict[int, list[MyDeckWinChance]] = Field(default_factory=dict)
    per_enemy_ref_win_pct: dict[int, int] = Field(default_factory=dict)


_COMPACT_TS_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})")


def parse_battle_epoch_sec(battle_time: Optional[str]) -> Optional[float]:
    raw = (battle_time or "").strip()
    if not raw:
        return None
    m = _COMPACT_TS_RE.match(raw)
    if m:
        y, mo, d, hh, mm, ss = (int(x) for x in m.groups())
        try:
            return datetime(y, mo, d, hh, mm, ss, tzinfo=timezone.utc).timestamp()
        except ValueError:
            return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def format_battle_age(battle_time: Optional[str], now_sec: Optional[float] = None) -> Optional[str]:
    ts = parse_battle_epoch_sec(battle_time)
    if ts is None:
        return None
    now = now_sec if now_sec is not None else datetime.now(timezone.utc).timestamp()
    diff = max(0, int(now - ts))
    if diff < 45:
        return "только что"
    if diff < 3600:
        return f"{max(1, diff // 60)}м назад"
    if diff < 86400:
        return f"{diff // 3600}ч назад"
    return f"{diff // 86400}д назад"
