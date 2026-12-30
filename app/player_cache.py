from __future__ import annotations

import os
import sqlite3
import threading
import time
from typing import Optional

from .fuzzy_matcher import (
    best_nickname_similarity,
    normalize_clan_name,
    normalize_for_match,
    string_similarity,
)
from .models import CachedPlayerEntry


class PlayerCache:
    """SQLite-backed local player cache for instant repeat encounters."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._db_path = db_path or os.getenv("PLAYER_CACHE_DB_PATH", "/tmp/cr_live_scout_players.db")
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path, check_same_thread=False)

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cached_players (
                    tag TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    norm_name TEXT NOT NULL,
                    clan_name TEXT NOT NULL,
                    clan_tag TEXT NOT NULL,
                    trophies INTEGER NOT NULL,
                    league_medals INTEGER,
                    updated_at_ms INTEGER NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cp_norm ON cached_players(norm_name)")

    def upsert(self, entry: CachedPlayerEntry) -> None:
        if not entry.tag or not entry.name:
            return
        now_ms = entry.updated_at_ms or int(time.time() * 1000)
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cached_players
                (tag, name, norm_name, clan_name, clan_tag, trophies, league_medals, updated_at_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.tag,
                    entry.name,
                    normalize_for_match(entry.name),
                    entry.clan_name,
                    entry.clan_tag,
                    entry.trophies,
                    entry.league_medals,
                    now_ms,
                ),
            )
            conn.execute(
                """
                DELETE FROM cached_players WHERE tag NOT IN (
                    SELECT tag FROM cached_players ORDER BY updated_at_ms DESC LIMIT 1000
                )
                """
            )

    def find_candidates(
        self,
        opponent_name: str,
        clan_name: str,
        trophies: Optional[int],
        league_medals: Optional[int],
    ) -> list[CachedPlayerEntry]:
        if not opponent_name.strip():
            return []
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                """
                SELECT tag, name, clan_name, clan_tag, trophies, league_medals, updated_at_ms
                FROM cached_players
                ORDER BY updated_at_ms DESC LIMIT 500
                """
            ).fetchall()

        soft_clan = normalize_clan_name(clan_name) if clan_name else ""
        scored: list[tuple[float, int, CachedPlayerEntry]] = []
        for tag, name, c_name, c_tag, tr, lm, upd in rows:
            name_sim = best_nickname_similarity(opponent_name, name)
            if name_sim < 0.72:
                continue
            clan_sim = (
                string_similarity(soft_clan, normalize_clan_name(c_name))
                if (soft_clan and c_name)
                else 0.5
            )
            if clan_name and c_name and clan_sim < 0.45 and name_sim < 0.95:
                continue
            medal_bonus = 0.0
            if league_medals is not None and lm is not None:
                diff = abs(league_medals - int(lm))
                medal_bonus = 0.15 if diff <= 80 else 0.05 if diff <= 220 else -0.08
            trophy_bonus = 0.0
            if trophies is not None and tr and int(tr) > 0:
                diff = abs(trophies - int(tr))
                trophy_bonus = 0.12 if diff <= 120 else 0.04 if diff <= 350 else -0.05

            score = name_sim * 0.75 + clan_sim * 0.15 + medal_bonus + trophy_bonus
            if score >= 0.70:
                entry = CachedPlayerEntry(
                    tag=tag,
                    name=name,
                    clan_name=c_name,
                    clan_tag=c_tag,
                    trophies=int(tr),
                    league_medals=int(lm) if lm is not None else None,
                    updated_at_ms=int(upd),
                )
                scored.append((score, int(upd), entry))

        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [t[2] for t in scored]
