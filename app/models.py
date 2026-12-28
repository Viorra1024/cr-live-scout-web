from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class GameMode(str, Enum):
    WAR = "WAR"
    LADDER = "LADDER"
    PATH_OF_LEGEND = "PATH_OF_LEGEND"
    CHALLENGE = "CHALLENGE"

    @property
    def title(self) -> str:
        return {
            GameMode.WAR: "Клановые войны (Дуэли и 1v1)",
            GameMode.LADDER: "Трофейная дорога",
            GameMode.PATH_OF_LEGEND: "Путь легенд",
            GameMode.CHALLENGE: "Испытания",
        }[self]

    @property
    def short_title(self) -> str:
        return {
            GameMode.WAR: "КВ / Дуэли",
            GameMode.LADDER: "Ладдер",
            GameMode.PATH_OF_LEGEND: "Путь легенд",
            GameMode.CHALLENGE: "Испытания",
        }[self]


class CardForm(str, Enum):
    NORMAL = "NORMAL"
    EVOLUTION = "EVOLUTION"
    HERO = "HERO"
    CHAMPION = "CHAMPION"


class DeckDuelStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    ACTIVE = "ACTIVE"
    USED = "USED"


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


class GeminiScanResult(BaseModel):
    opponent_name: str
    clan_name: str = ""
    opponent_trophies: Optional[int] = None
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

    @property
    def all_hints(self) -> list[str]:
        return [
            self.tank_defense_hint,
            self.air_defense_hint,
            self.anti_spam_hint,
            self.building_hint,
            self.elixir_cycle_hint,
        ]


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
    game_mode: GameMode = GameMode.WAR
    show_my_war_win_pct: bool = True
    supercell_base_url: str = "https://proxy.royaleapi.dev/v1"
    has_supercell_token: bool = False
    has_gemini_key: bool = False


class RoomConfigUpdate(BaseModel):
    player_tag: Optional[str] = None
    game_mode: Optional[GameMode] = None
    show_my_war_win_pct: Optional[bool] = None
    supercell_base_url: Optional[str] = None
    supercell_token: Optional[str] = None
    gemini_api_key: Optional[str] = None


class RoomStatePublic(BaseModel):
    room_id: str
    version: int = 1
    updated_at: float
    config: RoomConfig
    is_scanning: bool = False
    status_message: str = "Готов к работе. Отправьте скриншот через iPhone Shortcuts или кнопку ниже."
    error_message: Optional[str] = None
    last_scan_result: Optional[GeminiScanResult] = None
    last_scan_duration_ms: Optional[int] = None
    my_profile: Optional[PlayerProfile] = None
    my_decks: list[DeckInfo] = Field(default_factory=list)
    my_decks_from_cache: bool = False
    my_deck_statuses: dict[int, DeckDuelStatus] = Field(default_factory=dict)
    enemy_match: Optional[ClanMemberMatch] = None
    enemy_profile: Optional[PlayerProfile] = None
    enemy_decks: list[DeckInfo] = Field(default_factory=list)
    enemy_deck_statuses: dict[int, DeckDuelStatus] = Field(default_factory=dict)
    is_suspected_bot: bool = False
    bot_message: Optional[str] = None
    active_matchup: Optional[MatchupAnalysis] = None
    duel_recommendation: Optional[DuelRecommendation] = None
    # Keyed by enemy deck index -> list of MyDeckWinChance for my not-yet-played decks
    per_enemy_my_win_chances: dict[int, list[MyDeckWinChance]] = Field(default_factory=dict)
    # Keyed by enemy deck index -> single reference win % (my active/recommended deck vs that enemy deck)
    per_enemy_ref_win_pct: dict[int, int] = Field(default_factory=dict)
