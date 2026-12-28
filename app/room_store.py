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
    PlayerProfile,
    RoomConfig,
    RoomConfigUpdate,
    RoomStatePublic,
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
    updated_at: float = field(default_factory=time.time)
    player_tag: str = ""
    game_mode: GameMode = GameMode.WAR
    show_my_war_win_pct: bool = True
    supercell_base_url: str = DEFAULT_SUPERCELL_BASE_URL
    supercell_token: str = ""
    gemini_api_key: str = ""

    is_scanning: bool = False
    status_message: str = "Готов к работе. Отправьте скриншот через iPhone Shortcuts или кнопку загрузки."
    error_message: Optional[str] = None
    last_scan_result: Optional[GeminiScanResult] = None
    last_scan_duration_ms: Optional[int] = None

    my_profile: Optional[PlayerProfile] = None
    my_decks: list[DeckInfo] = field(default_factory=list)
    my_cached_war_decks: list[DeckInfo] = field(default_factory=list)
    my_decks_from_cache: bool = False
    my_deck_statuses: dict[int, DeckDuelStatus] = field(default_factory=dict)

    enemy_match: Optional[ClanMemberMatch] = None
    enemy_profile: Optional[PlayerProfile] = None
    enemy_decks: list[DeckInfo] = field(default_factory=list)
    enemy_deck_statuses: dict[int, DeckDuelStatus] = field(default_factory=dict)
    is_suspected_bot: bool = False
    bot_message: Optional[str] = None

    subscribers: set[asyncio.Queue[str]] = field(default_factory=set)

    def effective_supercell_token(self, override: Optional[str] = None) -> str:
        return (override or self.supercell_token or os.getenv("SUPERCELL_API_TOKEN", "")).strip()

    def effective_gemini_key(self, override: Optional[str] = None) -> str:
        return (override or self.gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()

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

    def _resolve_active_enemy_deck(self) -> Optional[DeckInfo]:
        for idx, st in self.enemy_deck_statuses.items():
            if st == DeckDuelStatus.ACTIVE and 0 <= idx < len(self.enemy_decks):
                return self.enemy_decks[idx]
        for idx in range(len(self.enemy_decks)):
            if self.enemy_deck_statuses.get(idx) != DeckDuelStatus.USED:
                return self.enemy_decks[idx]
        return self.enemy_decks[0] if self.enemy_decks else None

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
        active_enemy = self._resolve_active_enemy_deck()
        active_matchup = analyze_matchup(ref_my, active_enemy) if (ref_my and active_enemy) else None

        per_enemy_chances: dict[int, list] = {}
        per_enemy_ref: dict[int, int] = {}
        for e_idx, e_deck in enumerate(self.enemy_decks):
            if ref_my is not None:
                per_enemy_ref[e_idx] = analyze_matchup(ref_my, e_deck).win_chance_percent
            if self.show_my_war_win_pct and self.game_mode == GameMode.WAR and self.my_decks:
                per_enemy_chances[e_idx] = compute_my_deck_win_chances(
                    self.my_decks, self.my_deck_statuses, e_deck
                )

        return RoomStatePublic(
            room_id=self.room_id,
            version=self.version,
            updated_at=self.updated_at,
            config=RoomConfig(
                player_tag=self.player_tag,
                game_mode=self.game_mode,
                show_my_war_win_pct=self.show_my_war_win_pct,
                supercell_base_url=self.effective_base_url(),
                has_supercell_token=bool(self.effective_supercell_token()),
                has_gemini_key=bool(self.effective_gemini_key()),
            ),
            is_scanning=self.is_scanning,
            status_message=self.status_message,
            error_message=self.error_message,
            last_scan_result=self.last_scan_result,
            last_scan_duration_ms=self.last_scan_duration_ms,
            my_profile=self.my_profile,
            my_decks=self.my_decks,
            my_decks_from_cache=self.my_decks_from_cache,
            my_deck_statuses=self.my_deck_statuses,
            enemy_match=self.enemy_match,
            enemy_profile=self.enemy_profile,
            enemy_decks=self.enemy_decks,
            enemy_deck_statuses=self.enemy_deck_statuses,
            is_suspected_bot=self.is_suspected_bot,
            bot_message=self.bot_message,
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
            default_mode_str = os.getenv("DEFAULT_GAME_MODE", "WAR").upper()
            try:
                default_mode = GameMode(default_mode_str)
            except ValueError:
                default_mode = GameMode.WAR
            rec = RoomRecord(
                room_id=rid,
                player_tag=normalize_tag(os.getenv("DEFAULT_PLAYER_TAG", "")),
                game_mode=default_mode,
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
        if patch.game_mode is not None:
            room.game_mode = patch.game_mode
        if patch.show_my_war_win_pct is not None:
            room.show_my_war_win_pct = patch.show_my_war_win_pct
        if patch.supercell_base_url is not None and patch.supercell_base_url.strip():
            room.supercell_base_url = patch.supercell_base_url.strip().rstrip("/")
        if patch.supercell_token is not None and patch.supercell_token.strip():
            room.supercell_token = patch.supercell_token.strip()
        if patch.gemini_api_key is not None and patch.gemini_api_key.strip():
            room.gemini_api_key = patch.gemini_api_key.strip()
        room.error_message = None
        return self.publish(room)

    def apply_my_decks(
        self, room: RoomRecord, profile: PlayerProfile, fresh_decks: list[DeckInfo]
    ) -> RoomStatePublic:
        room.my_profile = profile
        if room.game_mode == GameMode.WAR:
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
        statuses[deck_index] = new_status
        return self.publish(room)

    def reset_duel(self, room: RoomRecord) -> RoomStatePublic:
        room.my_deck_statuses = {i: DeckDuelStatus.AVAILABLE for i in range(len(room.my_decks))}
        room.enemy_deck_statuses = {i: DeckDuelStatus.AVAILABLE for i in range(len(room.enemy_decks))}
        return self.publish(room)

    def clear_enemy(self, room: RoomRecord) -> RoomStatePublic:
        room.enemy_match = None
        room.enemy_profile = None
        room.enemy_decks = []
        room.enemy_deck_statuses = {}
        room.is_suspected_bot = False
        room.bot_message = None
        room.last_scan_result = None
        room.error_message = None
        room.status_message = "Результаты очищены. Готов к новому сканированию."
        return self.publish(room)

    def subscribe(self, room: RoomRecord) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=16)
        room.subscribers.add(q)
        return q

    def unsubscribe(self, room: RoomRecord, q: asyncio.Queue[str]) -> None:
        room.subscribers.discard(q)
