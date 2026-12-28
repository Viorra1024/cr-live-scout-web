from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from .deck_parser import merge_war_decks_with_cache
from .matchup_analyzer import (
    analyze_matchup,
    compute_my_deck_win_chances,
    recommend_best_next_duel_deck,
)
from .models import (
    ClanMemberMatch,
    DeckDuelStatus,
    DeckInfo,
    GameMode,
    GeminiScanResult,
    PipLayoutMode,
    PlayerProfile,
    RoomConfig,
    RoomConfigUpdate,
    RoomStatePublic,
    format_battle_age,
)
from .supercell_client import DEFAULT_SUPERCELL_BASE_URL, normalize_tag

_ROOM_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_room_id(raw: str) -> str:
    cleaned = _ROOM_ID_RE.sub("", (raw or "").strip())[:48]
    return cleaned or "default"


@dataclass
class RoomRecord:
    room_id: str
    version: int = 1
    scan_seq: int = 0
    updated_at: float = field(default_factory=time.time)

    player_tag: str = ""
    fallback_game_mode: GameMode = GameMode.WAR
    auto_detect_mode: bool = True
    show_my_war_win_pct: bool = True
    pip_layout: PipLayoutMode = PipLayoutMode.STRIP_8X1
    sound_on_scan: bool = False
    supercell_base_url: str = DEFAULT_SUPERCELL_BASE_URL
    supercell_token: str = ""
    gemini_api_key: str = ""

    effective_mode: GameMode = GameMode.WAR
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
    enemy_last_battle_time: Optional[str] = None
    enemy_search_source: Optional[str] = None

    my_profile: Optional[PlayerProfile] = None
    my_decks: list[DeckInfo] = field(default_factory=list)
    my_cached_war_decks: list[DeckInfo] = field(default_factory=list)
    my_decks_from_cache: bool = False
    my_deck_statuses: dict[int, DeckDuelStatus] = field(default_factory=dict)

    enemy_match: Optional[ClanMemberMatch] = None
    enemy_profile: Optional[PlayerProfile] = None
    enemy_decks: list[DeckInfo] = field(default_factory=list)
    enemy_deck_statuses: dict[int, DeckDuelStatus] = field(default_factory=dict)
    active_enemy_deck_index: int = 0

    subscribers: set[asyncio.Queue[str]] = field(default_factory=set)

    def effective_supercell_token(self, override: Optional[str] = None) -> str:
        return (override or self.supercell_token or os.getenv("SUPERCELL_API_TOKEN", "")).strip()

    def effective_gemini_key(self, override: Optional[str] = None) -> str:
        user_key = (override or self.gemini_api_key or "").strip()
        if user_key:
            return user_key
        allow_server = os.getenv("ALLOW_SERVER_GEMINI_KEY", "false").strip().lower() in ("1", "true", "yes", "on")
        if allow_server:
            return os.getenv("GEMINI_API_KEY", "").strip()
        return ""

    def effective_base_url(self, override: Optional[str] = None) -> str:
        return (
            override
            or self.supercell_base_url
            or os.getenv("SUPERCELL_BASE_URL", DEFAULT_SUPERCELL_BASE_URL)
        ).strip().rstrip("/")

    def _resolve_ref_my_deck(self, rec_idx: Optional[int]) -> Optional[DeckInfo]:
        for idx, st in self.my_deck_statuses.items():
            if st == DeckDuelStatus.ACTIVE and 0 <= idx < len(self.my_decks):
                return self.my_decks[idx]
        if rec_idx is not None and 0 <= rec_idx < len(self.my_decks):
            return self.my_decks[rec_idx]
        for idx in range(len(self.my_decks)):
            if self.my_deck_statuses.get(idx) != DeckDuelStatus.USED:
                return self.my_decks[idx]
        return self.my_decks[0] if self.my_decks else None

    def _resolve_active_enemy_idx(self) -> int:
        if not self.enemy_decks:
            return 0
        for idx, st in self.enemy_deck_statuses.items():
            if st == DeckDuelStatus.ACTIVE and 0 <= idx < len(self.enemy_decks):
                return idx
        if 0 <= self.active_enemy_deck_index < len(self.enemy_decks):
            if self.enemy_deck_statuses.get(self.active_enemy_deck_index) != DeckDuelStatus.USED:
                return self.active_enemy_deck_index
        for idx in range(len(self.enemy_decks)):
            if self.enemy_deck_statuses.get(idx) != DeckDuelStatus.USED:
                return idx
        return 0

    def to_public(self) -> RoomStatePublic:
        rec = (
            recommend_best_next_duel_deck(
                self.my_decks,
                self.my_deck_statuses,
                self.enemy_decks,
                self.enemy_deck_statuses,
            )
            if (self.my_decks and self.enemy_decks)
            else None
        )
        ref_my = self._resolve_ref_my_deck(rec.recommended_my_deck_index if rec else None)
        e_idx_active = self._resolve_active_enemy_idx()
        active_enemy = self.enemy_decks[e_idx_active] if (0 <= e_idx_active < len(self.enemy_decks)) else None
        active_matchup = analyze_matchup(ref_my, active_enemy) if (ref_my and active_enemy) else None

        # Refresh dynamic battle_age strings
        refreshed_enemy_decks = [
            d.model_copy(update={"battle_age": format_battle_age(d.battle_time)}) for d in self.enemy_decks
        ]
        enemy_age = format_battle_age(
            self.enemy_last_battle_time
            or (self.enemy_decks[0].battle_time if self.enemy_decks else None)
        )

        per_enemy_chances: dict[int, list] = {}
        per_enemy_ref: dict[int, int] = {}
        for e_idx, e_deck in enumerate(self.enemy_decks):
            if ref_my is not None:
                per_enemy_ref[e_idx] = analyze_matchup(ref_my, e_deck).win_chance_percent
            if self.show_my_war_win_pct and self.my_decks:
                per_enemy_chances[e_idx] = compute_my_deck_win_chances(
                    self.my_decks, self.my_deck_statuses, e_deck
                )

        return RoomStatePublic(
            room_id=self.room_id,
            version=self.version,
            scan_seq=self.scan_seq,
            updated_at=self.updated_at,
            config=RoomConfig(
                player_tag=self.player_tag,
                fallback_game_mode=self.fallback_game_mode,
                auto_detect_mode=self.auto_detect_mode,
                show_my_war_win_pct=self.show_my_war_win_pct,
                pip_layout=self.pip_layout,
                sound_on_scan=self.sound_on_scan,
                supercell_base_url=self.effective_base_url(),
                has_supercell_token=bool(self.effective_supercell_token()),
                has_gemini_key=bool(self.effective_gemini_key()),
            ),
            effective_mode=self.effective_mode,
            effective_mode_title=self.effective_mode.short_title,
            detected_mode_raw=self.detected_mode_raw,
            is_scanning=self.is_scanning,
            is_name_hidden=self.is_name_hidden,
            is_not_found_in_clans=self.is_not_found_in_clans,
            is_suspected_bot=self.is_suspected_bot,
            status_message=self.status_message,
            error_message=self.error_message,
            bot_message=self.bot_message,
            search_diagnostic=self.search_diagnostic,
            royale_api_url=self.royale_api_url,
            last_scan_result=self.last_scan_result,
            last_scan_duration_ms=self.last_scan_duration_ms,
            enemy_last_battle_age=enemy_age,
            enemy_search_source=self.enemy_search_source,
            my_profile=self.my_profile,
            my_decks=self.my_decks,
            my_decks_from_cache=self.my_decks_from_cache,
            my_deck_statuses=self.my_deck_statuses,
            enemy_match=self.enemy_match,
            enemy_profile=self.enemy_profile,
            enemy_decks=refreshed_enemy_decks,
            enemy_deck_statuses=self.enemy_deck_statuses,
            active_enemy_deck_index=e_idx_active,
            active_matchup=active_matchup,
            duel_recommendation=rec,
            per_enemy_my_win_chances=per_enemy_chances,
            per_enemy_ref_win_pct=per_enemy_ref,
        )


class RoomStore:
    def __init__(self) -> None:
        self._rooms: dict[str, RoomRecord] = {}

    def get_or_create(self, raw_room_id: str) -> RoomRecord:
        rid = sanitize_room_id(raw_room_id)
        rec = self._rooms.get(rid)
        if rec is None:
            mode_str = os.getenv("DEFAULT_GAME_MODE", "WAR").upper()
            try:
                default_mode = GameMode(mode_str)
            except ValueError:
                default_mode = GameMode.WAR
            rec = RoomRecord(
                room_id=rid,
                player_tag=normalize_tag(os.getenv("DEFAULT_PLAYER_TAG", "")),
                fallback_game_mode=default_mode,
                effective_mode=default_mode,
                supercell_base_url=os.getenv("SUPERCELL_BASE_URL", DEFAULT_SUPERCELL_BASE_URL),
            )
            self._rooms[rid] = rec
        return rec

    def publish(self, room: RoomRecord) -> RoomStatePublic:
        room.version += 1
        room.updated_at = time.time()
        public = room.to_public()
        payload = public.model_dump_json()
        dead: list[asyncio.Queue[str]] = []
        for q in room.subscribers:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(payload)
            except Exception:
                dead.append(q)
        for q in dead:
            room.subscribers.discard(q)
        return public

    def update_config(self, room: RoomRecord, patch: RoomConfigUpdate) -> RoomStatePublic:
        if patch.player_tag is not None:
            new_tag = normalize_tag(patch.player_tag)
            if new_tag != room.player_tag:
                room.my_cached_war_decks = []
                room.my_decks = []
                room.my_profile = None
                room.my_deck_statuses = {}
            room.player_tag = new_tag
        if patch.fallback_game_mode is not None:
            room.fallback_game_mode = patch.fallback_game_mode
            if not room.auto_detect_mode or room.detected_mode_raw is None:
                room.effective_mode = patch.fallback_game_mode
        if patch.auto_detect_mode is not None:
            room.auto_detect_mode = patch.auto_detect_mode
            if not room.auto_detect_mode:
                room.effective_mode = room.fallback_game_mode
        if patch.show_my_war_win_pct is not None:
            room.show_my_war_win_pct = patch.show_my_war_win_pct
        if patch.pip_layout is not None:
            room.pip_layout = patch.pip_layout
        if patch.sound_on_scan is not None:
            room.sound_on_scan = patch.sound_on_scan
        if patch.supercell_base_url is not None and patch.supercell_base_url.strip():
            room.supercell_base_url = patch.supercell_base_url.strip().rstrip("/")
        if patch.supercell_token is not None and patch.supercell_token.strip():
            room.supercell_token = patch.supercell_token.strip()
        if patch.gemini_api_key is not None and patch.gemini_api_key.strip():
            room.gemini_api_key = patch.gemini_api_key.strip()
        room.error_message = None
        return self.publish(room)

    def apply_my_decks(
        self, room: RoomRecord, profile: PlayerProfile, fresh_decks: list[DeckInfo], mode: GameMode
    ) -> RoomStatePublic:
        room.my_profile = profile
        if mode == GameMode.WAR:
            merged = merge_war_decks_with_cache(fresh_decks, room.my_cached_war_decks)
            room.my_cached_war_decks = merged
            room.my_decks = merged
            room.my_decks_from_cache = len(fresh_decks) < len(merged)
        else:
            room.my_decks = fresh_decks
            room.my_decks_from_cache = False
        room.my_deck_statuses = {
            i: room.my_deck_statuses.get(i, DeckDuelStatus.AVAILABLE)
            for i in range(len(room.my_decks))
        }
        return self.publish(room)

    def set_deck_status(
        self, room: RoomRecord, side: str, deck_index: int, new_status: DeckDuelStatus
    ) -> RoomStatePublic:
        statuses = room.my_deck_statuses if side == "my" else room.enemy_deck_statuses
        decks = room.my_decks if side == "my" else room.enemy_decks
        if not (0 <= deck_index < len(decks)):
            return room.to_public()
        if new_status == DeckDuelStatus.ACTIVE:
            for k, v in list(statuses.items()):
                if v == DeckDuelStatus.ACTIVE:
                    statuses[k] = DeckDuelStatus.AVAILABLE
            if side == "enemy":
                room.active_enemy_deck_index = deck_index
        statuses[deck_index] = new_status
        return self.publish(room)

    def select_active_enemy_deck(self, room: RoomRecord, deck_index: int) -> RoomStatePublic:
        if 0 <= deck_index < len(room.enemy_decks):
            room.active_enemy_deck_index = deck_index
        return self.publish(room)

    def reset_duel(self, room: RoomRecord) -> RoomStatePublic:
        room.my_deck_statuses = {i: DeckDuelStatus.AVAILABLE for i in range(len(room.my_decks))}
        room.enemy_deck_statuses = {i: DeckDuelStatus.AVAILABLE for i in range(len(room.enemy_decks))}
        room.active_enemy_deck_index = 0
        return self.publish(room)

    def clear_enemy(self, room: RoomRecord) -> RoomStatePublic:
        room.enemy_match = None
        room.enemy_profile = None
        room.enemy_decks = []
        room.enemy_deck_statuses = {}
        room.active_enemy_deck_index = 0
        room.enemy_last_battle_time = None
        room.enemy_search_source = None
        room.is_name_hidden = False
        room.is_suspected_bot = False
        room.bot_message = None
        room.last_scan_result = None
        room.error_message = None
        room.status_message = "Жду скан"
        return self.publish(room)

    def subscribe(self, room: RoomRecord) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=16)
        room.subscribers.add(q)
        return q

    def unsubscribe(self, room: RoomRecord, q: asyncio.Queue[str]) -> None:
        room.subscribers.discard(q)
