from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import time
from typing import Any, Optional
from urllib.parse import quote

import httpx

from .deck_parser import extract_latest_battle_time, parse_decks_for_mode, parse_player_profile
from .fuzzy_matcher import (
    find_best_member_match,
    find_best_pol_leaderboard_match,
    is_confident_wave1_match,
    normalize_for_match,
    rank_clans,
    score_player_match,
    string_similarity,
)
from .models import (
    CachedPlayerEntry,
    ClanCandidate,
    ClanMemberMatch,
    DeckInfo,
    GameMode,
    GeminiScanResult,
    PlayerProfile,
    PolLeaderboardEntry,
)
from .player_cache import PlayerCache

DEFAULT_SUPERCELL_BASE_URL = "https://proxy.royaleapi.dev/v1"
API_DEDUP_TTL_SEC = 60.0
POL_LEADERBOARD_TTL_SEC = 7 * 60.0
POL_MEDAL_TOLERANCE = 60
WAVE2_BATCH_SIZE = 8


def normalize_tag(raw: str) -> str:
    cleaned = (raw or "").strip().upper().replace(" ", "")
    if not cleaned:
        return ""
    return cleaned if cleaned.startswith("#") else f"#{cleaned}"


def parse_pol_leaderboard_json(data: dict[str, Any]) -> list[PolLeaderboardEntry]:
    items = data.get("items")
    if not isinstance(items, list):
        return []
    out: list[PolLeaderboardEntry] = []
    for obj in items:
        if not isinstance(obj, dict):
            continue
        tag = str(obj.get("tag") or "").strip()
        name = str(obj.get("name") or "").strip()
        elo = int(obj.get("eloRating") or obj.get("trophies") or 0)
        if not tag or not name or elo <= 0:
            continue
        clan = obj.get("clan") if isinstance(obj.get("clan"), dict) else {}
        out.append(
            PolLeaderboardEntry(
                tag=tag,
                name=name,
                elo_rating=elo,
                clan_name=str(clan.get("name") or "").strip(),
                clan_tag=str(clan.get("tag") or "").strip(),
            )
        )
    return out


class SupercellClient:
    def __init__(self, player_cache: Optional[PlayerCache] = None, timeout: float = 15.0) -> None:
        self._timeout = timeout
        self.player_cache = player_cache or PlayerCache()
        self._dedup_cache: dict[str, tuple[dict[str, Any], float]] = {}
        self._player_fetch_cache: dict[str, tuple[tuple[PlayerProfile, list[dict[str, Any]]], float]] = {}
        self._pol_lock = asyncio.Lock()
        self._pol_snapshot: Optional[tuple[list[PolLeaderboardEntry], float]] = None

    def _headers(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token.strip()}", "Accept": "application/json"}

    def _base(self, base_url: str) -> str:
        return (base_url or DEFAULT_SUPERCELL_BASE_URL).strip().rstrip("/")

    async def _get_profile(
        self, client: httpx.AsyncClient, base_url: str, token: str, tag: str
    ) -> PlayerProfile:
        enc = quote(normalize_tag(tag), safe="")
        resp = await client.get(f"{self._base(base_url)}/players/{enc}", headers=self._headers(token))
        if resp.status_code != 200:
            hint = " (проверьте IP токена или используйте proxy.royaleapi.dev/v1)" if resp.status_code == 403 else ""
            raise RuntimeError(f"Supercell /players HTTP {resp.status_code}: {resp.text[:160]}{hint}")
        return parse_player_profile(resp.json())

    async def _get_battlelog(
        self, client: httpx.AsyncClient, base_url: str, token: str, tag: str
    ) -> list[dict[str, Any]]:
        enc = quote(normalize_tag(tag), safe="")
        resp = await client.get(
            f"{self._base(base_url)}/players/{enc}/battlelog", headers=self._headers(token)
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Supercell /battlelog HTTP {resp.status_code}: {resp.text[:160]}")
        data = resp.json()
        return data if isinstance(data, list) else []

    async def _fetch_profile_and_battlelog_cached(
        self, client: httpx.AsyncClient, base_url: str, token: str, tag: str
    ) -> tuple[PlayerProfile, list[dict[str, Any]]]:
        norm_tag = normalize_tag(tag)
        key = f"{self._base(base_url)}|{norm_tag}"
        now = time.time()
        cached = self._player_fetch_cache.get(key)
        if cached and (now - cached[1]) <= API_DEDUP_TTL_SEC:
            return cached[0]
        profile, battlelog = await asyncio.gather(
            self._get_profile(client, base_url, token, norm_tag),
            self._get_battlelog(client, base_url, token, norm_tag),
        )
        self._player_fetch_cache[key] = ((profile, battlelog), time.time())
        return profile, battlelog

    async def fetch_player_with_decks(
        self, base_url: str, token: str, player_tag: str, mode: GameMode
    ) -> tuple[PlayerProfile, list[DeckInfo]]:
        clean_token = token.strip()
        if not clean_token:
            raise ValueError("Не указан SUPERCELL_API_TOKEN")
        tag = normalize_tag(player_tag)
        if not tag:
            raise ValueError("Не указан тег игрока")
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            profile, battlelog = await self._fetch_profile_and_battlelog_cached(
                client, base_url, clean_token, tag
            )
            return profile, parse_decks_for_mode(battlelog, mode, profile)

    async def _search_clans(
        self, client: httpx.AsyncClient, base_url: str, token: str, clan_name: str, limit: int
    ) -> list[ClanCandidate]:
        resp = await client.get(
            f"{self._base(base_url)}/clans",
            params={"name": clan_name.strip(), "limit": limit},
            headers=self._headers(token),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Supercell /clans HTTP {resp.status_code}: {resp.text[:160]}")
        items = resp.json().get("items") or []
        return [
            ClanCandidate(
                tag=str(c.get("tag") or ""),
                name=str(c.get("name") or ""),
                members_count=int(c.get("members") or 0),
                clan_score=int(c.get("clanScore") or 0),
            )
            for c in items
            if isinstance(c, dict)
        ]

    async def _get_clan_members_scored(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        token: str,
        clan: ClanCandidate,
        opponent_name: str,
        target_trophies: Optional[int],
    ) -> list[ClanMemberMatch]:
        enc = quote(normalize_tag(clan.tag), safe="")
        try:
            resp = await client.get(
                f"{self._base(base_url)}/clans/{enc}/members", headers=self._headers(token)
            )
            if resp.status_code != 200:
                return []
            items = resp.json().get("items") or []
        except Exception:
            return []

        out: list[ClanMemberMatch] = []
        for m in items:
            if not isinstance(m, dict):
                continue
            m_name = str(m.get("name") or "")
            m_trophies = int(m.get("trophies") or 0)
            score = score_player_match(
                target_name=opponent_name,
                target_trophies=target_trophies,
                member_name=m_name,
                member_trophies=m_trophies,
                clan_similarity=clan.similarity_score,
            )
            out.append(
                ClanMemberMatch(
                    tag=str(m.get("tag") or ""),
                    name=m_name,
                    trophies=m_trophies,
                    clan_name=clan.name,
                    clan_tag=clan.tag,
                    match_score=score,
                )
            )
        return out

    async def _get_or_fetch_pol_leaderboard(
        self, client: httpx.AsyncClient, base_url: str, token: str
    ) -> list[PolLeaderboardEntry]:
        async with self._pol_lock:
            now = time.time()
            if self._pol_snapshot and (now - self._pol_snapshot[1]) <= POL_LEADERBOARD_TTL_SEC:
                return self._pol_snapshot[0]

            base = self._base(base_url)
            # 1. Direct current rankings endpoint
            try:
                r = await client.get(
                    f"{base}/locations/global/pathoflegends/players",
                    params={"limit": 1000},
                    headers=self._headers(token),
                )
                if r.status_code == 200:
                    entries = parse_pol_leaderboard_json(r.json())
                    if entries:
                        self._pol_snapshot = (entries, now)
                        return entries
            except Exception:
                pass

            # 2. Discover latest season IDs from /locations/global/seasons
            season_ids: list[str] = []
            try:
                r_s = await client.get(f"{base}/locations/global/seasons", headers=self._headers(token))
                if r_s.status_code == 200:
                    s_items = r_s.json().get("items") or []
                    for item in reversed(s_items[-3:]):
                        if isinstance(item, dict) and item.get("id"):
                            season_ids.append(str(item["id"]))
            except Exception:
                pass

            now_dt = datetime.now(timezone.utc)
            for ym in (
                f"{now_dt.year:04d}-{now_dt.month:02d}",
                f"{now_dt.year if now_dt.month > 1 else now_dt.year - 1:04d}-{now_dt.month - 1 if now_dt.month > 1 else 12:02d}",
            ):
                if ym not in season_ids:
                    season_ids.append(ym)

            for sid in season_ids:
                try:
                    r_p = await client.get(
                        f"{base}/locations/global/pathoflegends/{sid}/rankings/players",
                        params={"limit": 1000},
                        headers=self._headers(token),
                    )
                    if r_p.status_code == 200:
                        entries = parse_pol_leaderboard_json(r_p.json())
                        if entries:
                            self._pol_snapshot = (entries, now)
                            return entries
                except Exception:
                    continue

            return self._pol_snapshot[0] if self._pol_snapshot else []

    async def find_opponent_cascade(
        self,
        base_url: str,
        token: str,
        scan: GeminiScanResult,
        mode: GameMode,
    ) -> dict[str, Any]:
        """
        3-tier search cascade + 60s API dedup cache:
        0) If name_hidden -> immediate hidden status
        1) Two-wave clan bridge (Wave 1: top-10 exactMatch -> clanScore -> members; Wave 2: #11..35 in batches of 8)
        2) Cached Path of Legends global leaderboard filtered by league_medals ±60 + fuzzy matching
        3) Local SQLite player cache for instant repeat matches
        """
        if scan.name_hidden:
            return {"status": "name_hidden", "reason": "Ник скрыт режимом"}

        clean_token = token.strip()
        if not clean_token:
            raise ValueError("Не указан SUPERCELL_API_TOKEN")

        opponent_name = scan.opponent_name.strip()
        clan_name = scan.clan_name.strip()
        trophies = scan.trophies
        medals = scan.league_medals

        dedup_key = "|".join(
            [
                self._base(base_url),
                mode.value,
                normalize_for_match(opponent_name),
                normalize_for_match(clan_name),
                str(trophies or -1),
                str(medals or -1),
            ]
        )
        now = time.time()
        cached_res = self._dedup_cache.get(dedup_key)
        if cached_res and (now - cached_res[1]) <= API_DEDUP_TTL_SEC:
            return cached_res[0]

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            # Fast-path check in local SQLite cache for exact repeat opponents
            cached_candidates = self.player_cache.find_candidates(opponent_name, clan_name, trophies, medals)
            exact_cached = next(
                (
                    c
                    for c in cached_candidates
                    if normalize_for_match(c.name) == normalize_for_match(opponent_name)
                    and (not clan_name or not c.clan_name or string_similarity(clan_name, c.clan_name) >= 0.72)
                ),
                None,
            )
            if exact_cached is not None:
                res = await self._build_found(
                    client,
                    base_url,
                    clean_token,
                    ClanMemberMatch(
                        tag=exact_cached.tag,
                        name=exact_cached.name,
                        trophies=exact_cached.trophies,
                        clan_name=exact_cached.clan_name or "Локальный кэш",
                        clan_tag=exact_cached.clan_tag,
                        match_score=1.0,
                    ),
                    mode,
                    medals,
                    "Кэш игроков",
                )
                self._dedup_cache[dedup_key] = (res, time.time())
                return res

            matched: Optional[ClanMemberMatch] = None
            source = "Клан"
            high_league = (
                mode == GameMode.PATH_OF_LEGEND
                or (medals is not None and medals >= 1200)
                or (trophies is not None and trophies >= 7500)
            )
            min_members = 10 if high_league else 1

            # Tier 1: Two-Wave Clan Bridge
            if clan_name:
                w1_raw = await self._search_clans(client, base_url, clean_token, clan_name, limit=20)
                w1_clans = rank_clans(clan_name, w1_raw, limit=10, min_members=min_members)
                if not w1_clans and min_members > 1:
                    w1_clans = rank_clans(clan_name, w1_raw, limit=10, min_members=1)

                w1_lists = await asyncio.gather(
                    *(
                        self._get_clan_members_scored(client, base_url, clean_token, c, opponent_name, trophies)
                        for c in w1_clans
                    )
                )
                w1_members = [m for sub in w1_lists for m in sub]
                w1_best = find_best_member_match(opponent_name, trophies, w1_members)

                if is_confident_wave1_match(opponent_name, trophies, w1_best):
                    matched = w1_best
                    source = "Клан (Волна 1)"
                else:
                    checked_tags = {c.tag for c in w1_clans}
                    w2_raw = await self._search_clans(client, base_url, clean_token, clan_name, limit=50)
                    ranked50 = rank_clans(clan_name, w2_raw, limit=35, min_members=min_members)
                    w2_clans = [c for c in ranked50 if c.tag not in checked_tags][:25]

                    w2_members: list[ClanMemberMatch] = []
                    for i in range(0, len(w2_clans), WAVE2_BATCH_SIZE):
                        batch = w2_clans[i : i + WAVE2_BATCH_SIZE]
                        b_lists = await asyncio.gather(
                            *(
                                self._get_clan_members_scored(
                                    client, base_url, clean_token, c, opponent_name, trophies
                                )
                                for c in batch
                            )
                        )
                        b_flat = [m for sub in b_lists for m in sub]
                        w2_members.extend(b_flat)
                        b_best = find_best_member_match(opponent_name, trophies, b_flat)
                        if is_confident_wave1_match(opponent_name, trophies, b_best):
                            matched = b_best
                            source = "Клан (Волна 2)"
                            break

                    if matched is None:
                        combined = find_best_member_match(opponent_name, trophies, w1_members + w2_members)
                        if combined is not None:
                            matched = combined
                            source = "Клан (Волна 1)" if combined in w1_members else "Клан (Волна 2)"

            # Tier 2: Path of Legends Ultimate Champion leaderboard (medals ±60)
            if matched is None and medals is not None and medals > 0:
                pol_entries = await self._get_or_fetch_pol_leaderboard(client, base_url, clean_token)
                pol_match = find_best_pol_leaderboard_match(
                    opponent_name, medals, pol_entries, medal_tolerance=POL_MEDAL_TOLERANCE
                )
                if pol_match is not None:
                    matched = pol_match
                    source = "Лидерборд PoL"

            # Tier 3: Local SQLite player cache fuzzy fallback
            if matched is None and cached_candidates:
                top_c = cached_candidates[0]
                matched = ClanMemberMatch(
                    tag=top_c.tag,
                    name=top_c.name,
                    trophies=top_c.trophies,
                    clan_name=top_c.clan_name or "Локальный кэш",
                    clan_tag=top_c.clan_tag,
                    match_score=string_similarity(opponent_name, top_c.name),
                )
                source = "Кэш игроков"

            if matched is None:
                if not clan_name and medals is None:
                    reason = f"Игрок «{opponent_name}» без клана и без медалей лиги — вне топа PoL или ИИ-бот."
                elif not clan_name and medals is not None:
                    reason = f"Игрок «{opponent_name}» ({medals} мед.) не найден в топ-лидерборде PoL (±{POL_MEDAL_TOLERANCE}) и кэше."
                else:
                    reason = f"Игрок «{opponent_name}» не найден после 2 волн по кланам «{clan_name}» — вероятно, серверный ИИ-бот."
                bot_res = {"status": "bot", "reason": reason}
                self._dedup_cache[dedup_key] = (bot_res, time.time())
                return bot_res

            found_res = await self._build_found(
                client, base_url, clean_token, matched, mode, medals, source
            )
            self._dedup_cache[dedup_key] = (found_res, time.time())
            return found_res

    async def _build_found(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        token: str,
        match: ClanMemberMatch,
        mode: GameMode,
        league_medals: Optional[int],
        source: str,
    ) -> dict[str, Any]:
        profile, battlelog = await self._fetch_profile_and_battlelog_cached(
            client, base_url, token, match.tag
        )
        decks = parse_decks_for_mode(battlelog, mode, profile)
        last_bt = extract_latest_battle_time(battlelog)

        self.player_cache.upsert(
            CachedPlayerEntry(
                tag=profile.tag,
                name=profile.name,
                clan_name=profile.clan_name or match.clan_name,
                clan_tag=profile.clan_tag or match.clan_tag,
                trophies=profile.trophies,
                league_medals=league_medals,
                updated_at_ms=int(time.time() * 1000),
            )
        )
        return {
            "status": "found",
            "match": match,
            "profile": profile,
            "decks": decks,
            "last_battle_time": last_bt,
            "search_source": source,
        }
