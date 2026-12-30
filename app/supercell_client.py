from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import re
import time
from typing import Any, Optional
from urllib.parse import quote

import httpx

from .deck_parser import extract_latest_battle_time, parse_decks_for_mode, parse_player_profile
from .fuzzy_matcher import (
    best_nickname_similarity,
    build_clan_prefix_fallback_variants,
    build_clan_search_variants,
    build_latin_fallback_queries,
    detect_script_tag,
    find_best_member_match,
    find_best_pol_leaderboard_match,
    is_confident_wave1_match,
    normalize_clan_name,
    normalize_for_match,
    normalize_homoglyphs,
    rank_clans,
    score_player_match,
    string_similarity,
    strip_edge_punctuation,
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
POL_STAGE_TIMEOUT_SEC = 4.5
POL_MEDAL_TOLERANCE = 60
WAVE2_BATCH_SIZE = 8
POPULAR_MIN_MEMBERS = 15
FAST_HTTP_TIMEOUT = httpx.Timeout(connect=4.0, read=5.0, write=5.0, pool=5.0)

_TAG_URL_RE = re.compile(r"/player/([0289PYLQGRJCUV]{3,12})", re.IGNORECASE)
_TAG_HASH_RE = re.compile(r"#([0289PYLQGRJCUV]{3,12})", re.IGNORECASE)
_TAG_BARE_RE = re.compile(r"^#?[0289PYLQGRJCUV]{3,12}$", re.IGNORECASE)
_RAPI_PLAYER_RE = re.compile(r'href="/player/([0289PYLQGRJCUV]{3,12})"[^>]*>([^<]*)</a>', re.IGNORECASE)
_RAPI_CLAN_RE = re.compile(r'href="/clan/[0289PYLQGRJCUV]{3,12}"[^>]*>([^<]*)</a>', re.IGNORECASE)


def normalize_tag(raw: str) -> str:
    cleaned = (raw or "").strip().upper().replace(" ", "")
    if not cleaned:
        return ""
    return cleaned if cleaned.startswith("#") else f"#{cleaned}"


def extract_tag_from_text(raw: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    m = _TAG_URL_RE.search(cleaned)
    if m:
        return f"#{m.group(1).upper()}"
    m = _TAG_HASH_RE.search(cleaned)
    if m:
        return f"#{m.group(1).upper()}"
    bare = cleaned.upper().replace(" ", "")
    if _TAG_BARE_RE.match(bare):
        return bare if bare.startswith("#") else f"#{bare}"
    return ""


def build_royaleapi_search_url(opponent_name: str) -> str:
    return f"https://royaleapi.com/player/search/results?q={quote(opponent_name.strip(), safe='')}"


def is_cloudflare_challenge(html: str) -> bool:
    low = (html or "").lower()
    return (
        "cf-browser-verification" in low
        or "just a moment..." in low
        or "challenge-platform" in low
        or "attention required! | cloudflare" in low
    )


def parse_royaleapi_search_html(html: str, limit: int = 50) -> list[dict[str, str]]:
    matches = list(_RAPI_PLAYER_RE.finditer(html))
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for idx, m in enumerate(matches):
        if len(out) >= limit:
            break
        tag = f"#{m.group(1).upper()}"
        if tag in seen:
            continue
        seen.add(tag)
        name = m.group(2).strip()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else min(len(html), m.end() + 600)
        chunk = html[m.end() : max(m.end(), end)]
        cm = _RAPI_CLAN_RE.search(chunk)
        clan_name = cm.group(1).strip() if cm else ""
        out.append({"tag": tag, "name": name, "clan_name": clan_name})
    return out


def _soft_clan_sim(target_clan: str, candidate_clan: str) -> float:
    norm_t = normalize_clan_name(target_clan)
    norm_c = normalize_clan_name(candidate_clan)
    if not norm_t or not norm_c:
        return 0.0
    return string_similarity(norm_t, norm_c)


def pick_best_royaleapi_candidate(
    opponent_name: str, clan_name: str, candidates: list[dict[str, str]]
) -> Optional[dict[str, str]]:
    if not candidates:
        return None
    exact_nick = [
        c
        for c in candidates
        if c.get("name") and best_nickname_similarity(opponent_name, c["name"]) >= 0.99
    ]
    if len(exact_nick) == 1:
        return exact_nick[0]
    if len(exact_nick) > 1 and clan_name:
        clan_hits = [
            (c, _soft_clan_sim(clan_name, c.get("clan_name", "")))
            for c in exact_nick
        ]
        clan_hits = [pair for pair in clan_hits if pair[1] >= 0.65]
        if clan_hits:
            return max(clan_hits, key=lambda pair: pair[1])[0]

    best_item = None
    best_score = -1.0
    best_clan_sim = 0.0
    for c in candidates:
        n_sim = best_nickname_similarity(opponent_name, c["name"]) if c.get("name") else 0.7
        c_sim = _soft_clan_sim(clan_name, c.get("clan_name", "")) if (clan_name and c.get("clan_name")) else 0.0
        score = (n_sim * 0.55 + c_sim * 0.45) if clan_name else n_sim
        if score > best_score:
            best_score = score
            best_clan_sim = c_sim
            best_item = c
    if best_item is None:
        return None
    if clan_name:
        return best_item if (best_clan_sim >= 0.65 and best_score >= 0.72) else None
    return best_item if best_score >= 0.85 else None


_HTTP_CODE_RE = re.compile(r"HTTP\s+(\d{3})")


def format_clan_api_error(exc: Exception) -> str:
    msg = str(exc) or ""
    m = _HTTP_CODE_RE.search(msg)
    if m:
        code = m.group(1)
        hint = " (проверьте IP/прокси)" if code == "403" else " (лимит запросов)" if code == "429" else ""
        return f"Ошибка API: HTTP {code}{hint}"
    if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError)):
        return "Таймаут кланов"
    low = msg.lower()
    if "ssl" in low or "certificate" in low:
        return "Ошибка SSL при запросе кланов"
    if isinstance(exc, httpx.ConnectError) or "name or service not known" in low or "nodename" in low:
        return "Ошибка DNS/сети при запросе кланов"
    return f"Ошибка API кланов: {msg[:70] or type(exc).__name__}"


def format_stage_timings(
    ocr_ms: Optional[int] = None,
    clans_ms: Optional[int] = None,
    pol_ms: Optional[int] = None,
    royaleapi_ms: Optional[int] = None,
    ocr_model: Optional[str] = None,
    clans_checked: Optional[int] = None,
    royaleapi_found: Optional[int] = None,
) -> str:
    def _fmt(ms: int) -> str:
        return f"{ms / 1000.0:.1f}с"

    parts: list[str] = []
    if ocr_ms is not None:
        model_tag = f" [{ocr_model}]" if ocr_model else ""
        parts.append(f"OCR {_fmt(ocr_ms)}{model_tag}")
    if clans_ms is not None:
        checked_tag = f" (проверено {clans_checked})" if clans_checked is not None else ""
        parts.append(f"Кланы {_fmt(clans_ms)}{checked_tag}")
    if pol_ms is not None:
        parts.append(f"PoL {_fmt(pol_ms)}")
    if royaleapi_ms is not None:
        detail = ""
        if royaleapi_found is not None:
            detail = " (0 игроков)" if royaleapi_found == 0 else f" (найдено {royaleapi_found}, совпал 0)"
        parts.append(f"RoyaleAPI {_fmt(royaleapi_ms)}{detail}")
    return " • ".join(parts)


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
        self._bg_tasks: set[asyncio.Task[Any]] = set()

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

    async def fetch_opponent_by_tag(
        self, base_url: str, token: str, raw_tag: str, mode: GameMode
    ) -> dict[str, Any]:
        clean_token = token.strip()
        if not clean_token:
            raise ValueError("Не указан SUPERCELL_API_TOKEN")
        tag = extract_tag_from_text(raw_tag)
        if not tag:
            raise ValueError("Неверный тег игрока (ожидается #...)")
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            return await self._build_found(
                client,
                base_url,
                clean_token,
                ClanMemberMatch(tag=tag, name=tag, trophies=0, clan_name="", clan_tag="", match_score=1.0),
                mode,
                None,
                "По тегу",
            )

    async def _search_clans(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        token: str,
        clan_name: str,
        limit: int,
        min_members: Optional[int] = None,
    ) -> list[ClanCandidate]:
        params: dict[str, Any] = {"name": clan_name.strip(), "limit": limit}
        if min_members and min_members > 0:
            params["minMembers"] = min_members
        resp = await client.get(
            f"{self._base(base_url)}/clans",
            params=params,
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

    async def _search_royaleapi_by_name(
        self, client: httpx.AsyncClient, opponent_name: str
    ) -> tuple[list[dict[str, str]], bool]:
        url = build_royaleapi_search_url(opponent_name)
        try:
            resp = await client.get(
                url,
                headers={"Accept": "text/html,application/xhtml+xml", "User-Agent": "CRLiveScout/1.0"},
                follow_redirects=True,
                timeout=8.0,
            )
            body = resp.text or ""
            if resp.status_code in (403, 503) or is_cloudflare_challenge(body):
                return [], True
            if resp.status_code != 200:
                return [], False
            return parse_royaleapi_search_html(body, limit=50), False
        except Exception:
            return [], True

    async def _get_or_fetch_pol_leaderboard_non_blocking(
        self, base_url: str, token: str
    ) -> list[PolLeaderboardEntry]:
        """Never blocks the current scan longer than 4.5s for Path of Legends leaderboard refresh."""
        now = time.time()
        if self._pol_snapshot and (now - self._pol_snapshot[1]) <= POL_LEADERBOARD_TTL_SEC:
            return self._pol_snapshot[0]

        async def _bg_refresh() -> list[PolLeaderboardEntry]:
            async with httpx.AsyncClient(timeout=FAST_HTTP_TIMEOUT) as pol_client:
                return await self._get_or_fetch_pol_leaderboard(pol_client, base_url, token)

        task = asyncio.create_task(_bg_refresh())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=POL_STAGE_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            return self._pol_snapshot[0] if self._pol_snapshot else []
        except Exception:
            return self._pol_snapshot[0] if self._pol_snapshot else []

    async def _get_or_fetch_pol_leaderboard(
        self, client: httpx.AsyncClient, base_url: str, token: str
    ) -> list[PolLeaderboardEntry]:
        async with self._pol_lock:
            now = time.time()
            if self._pol_snapshot and (now - self._pol_snapshot[1]) <= POL_LEADERBOARD_TTL_SEC:
                return self._pol_snapshot[0]

            base = self._base(base_url)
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
        ocr_duration_ms: Optional[int] = None,
    ) -> dict[str, Any]:
        if scan.name_hidden:
            return {"status": "name_hidden", "reason": "Ник скрыт режимом"}

        clean_token = token.strip()
        if not clean_token:
            raise ValueError("Не указан SUPERCELL_API_TOKEN")

        raw_name = scan.opponent_name.strip()
        raw_clan = scan.clan_name.strip()
        opponent_name = normalize_homoglyphs(raw_name)
        clan_name = normalize_homoglyphs(raw_clan)
        script_tag = (
            detect_script_tag(raw_clan, clan_name)
            if clan_name
            else detect_script_tag(raw_name, opponent_name)
        )
        clean_search_base = strip_edge_punctuation(opponent_name)
        if len(clean_search_base) < 2:
            clean_search_base = opponent_name
        latin_fallbacks = build_latin_fallback_queries(opponent_name)[:2]
        preferred_browser_base = latin_fallbacks[0] if latin_fallbacks else clean_search_base
        rapi_url = build_royaleapi_search_url(preferred_browser_base)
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

        async with httpx.AsyncClient(timeout=FAST_HTTP_TIMEOUT) as client:
            cached_candidates = self.player_cache.find_candidates(opponent_name, clan_name, trophies, medals)
            exact_cached = next(
                (
                    c
                    for c in cached_candidates
                    if best_nickname_similarity(opponent_name, c.name) >= 0.99
                    and (not clan_name or not c.clan_name or _soft_clan_sim(clan_name, c.clan_name) >= 0.72)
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
                res["clans_checked"] = 0
                res["timings"] = format_stage_timings(
                    ocr_ms=ocr_duration_ms,
                    ocr_model=scan.model_used or None,
                )
                self._dedup_cache[dedup_key] = (res, time.time())
                return res

            matched: Optional[ClanMemberMatch] = None
            source = "Клан"
            checked_clan_tags: set[str] = set()
            high_league = (
                mode == GameMode.PATH_OF_LEGEND
                or (medals is not None and medals >= 1200)
                or (trophies is not None and trophies >= 7500)
            )
            min_members = 10 if high_league else 1

            clan_api_error: Optional[str] = None
            clan_zero_api_results = False
            clans_ms: Optional[int] = None
            pol_ms: Optional[int] = None
            royaleapi_ms: Optional[int] = None

            # Tier 1: Two-Wave Clan Bridge + dot/prefix fallback variants (NEVER swallow API errors)
            if clan_name:
                clans_t0 = time.perf_counter()
                all_clan_members: list[ClanMemberMatch] = []
                any_api_success = False
                any_raw_clan_found = False

                async def _run_clan_query(query_clan: str, is_primary: bool, allow_wave2: bool) -> None:
                    nonlocal matched, source, clan_api_error, any_api_success, any_raw_clan_found
                    if matched is not None:
                        return
                    try:
                        w1_raw = await self._search_clans(client, base_url, clean_token, query_clan, limit=20)
                    except Exception as exc:
                        clan_api_error = format_clan_api_error(exc)
                        return

                    any_api_success = True
                    if w1_raw:
                        any_raw_clan_found = True

                    w1_clans = [
                        c for c in rank_clans(query_clan, w1_raw, limit=10, min_members=min_members)
                        if c.tag not in checked_clan_tags
                    ]
                    for c in w1_clans:
                        checked_clan_tags.add(c.tag)

                    w1_lists = await asyncio.gather(
                        *(
                            self._get_clan_members_scored(client, base_url, clean_token, c, opponent_name, trophies)
                            for c in w1_clans
                        )
                    ) if w1_clans else []
                    w1_members = [m for sub in w1_lists for m in sub]
                    all_clan_members.extend(w1_members)
                    w1_best = find_best_member_match(opponent_name, trophies, w1_members)
                    if is_confident_wave1_match(opponent_name, trophies, w1_best):
                        matched = w1_best
                        source = f"Клан (Волна 1, {len(checked_clan_tags)} кл.)"
                        return

                    if allow_wave2 and len(w1_raw) >= 10:
                        try:
                            w2_raw = await self._search_clans(
                                client,
                                base_url,
                                clean_token,
                                query_clan,
                                limit=50,
                                min_members=POPULAR_MIN_MEMBERS,
                            )
                            if not w2_raw:
                                w2_raw = await self._search_clans(
                                    client,
                                    base_url,
                                    clean_token,
                                    query_clan,
                                    limit=50,
                                )
                        except Exception as exc:
                            if clan_api_error is None:
                                clan_api_error = format_clan_api_error(exc)
                            return
                        ranked50 = rank_clans(query_clan, w2_raw, limit=50, min_members=min_members)
                        w2_clans = [c for c in ranked50 if c.tag not in checked_clan_tags][
                            : (40 if is_primary else 10)
                        ]
                        for i in range(0, len(w2_clans), WAVE2_BATCH_SIZE):
                            batch = w2_clans[i : i + WAVE2_BATCH_SIZE]
                            for c in batch:
                                checked_clan_tags.add(c.tag)
                            b_lists = await asyncio.gather(
                                *(
                                    self._get_clan_members_scored(
                                        client, base_url, clean_token, c, opponent_name, trophies
                                    )
                                    for c in batch
                                )
                            )
                            b_flat = [m for sub in b_lists for m in sub]
                            all_clan_members.extend(b_flat)
                            b_best = find_best_member_match(opponent_name, trophies, b_flat)
                            if is_confident_wave1_match(opponent_name, trophies, b_best):
                                matched = b_best
                                source = f"Клан (Волна 2, {len(checked_clan_tags)} кл.)"
                                break

                for v_idx, query_clan in enumerate(build_clan_search_variants(clan_name)):
                    if matched is not None:
                        break
                    await _run_clan_query(
                        query_clan=query_clan,
                        is_primary=(v_idx == 0),
                        allow_wave2=(v_idx == 0 or len(checked_clan_tags) < 20),
                    )
                    if clan_api_error is not None and not any_api_success:
                        break

                if matched is None and any_api_success and not any_raw_clan_found:
                    for prefix_q in build_clan_prefix_fallback_variants(clan_name):
                        if matched is not None:
                            break
                        await _run_clan_query(query_clan=prefix_q, is_primary=False, allow_wave2=False)
                        if checked_clan_tags:
                            break

                if matched is None and all_clan_members:
                    combined = find_best_member_match(opponent_name, trophies, all_clan_members)
                    if combined is not None:
                        matched = combined
                        source = f"Клан ({len(checked_clan_tags)} кл.)"

                if any_api_success and not any_raw_clan_found:
                    clan_zero_api_results = True
                clans_ms = int((time.perf_counter() - clans_t0) * 1000)

            # Tier 2: Path of Legends leaderboard (medals ±60, non-blocking max 4.5s)
            if matched is None and medals is not None and medals > 0:
                pol_t0 = time.perf_counter()
                pol_entries = await self._get_or_fetch_pol_leaderboard_non_blocking(base_url, clean_token)
                pol_match = find_best_pol_leaderboard_match(
                    opponent_name, medals, pol_entries, medal_tolerance=POL_MEDAL_TOLERANCE
                )
                if pol_match is not None:
                    matched = pol_match
                    source = "Лидерборд PoL"
                pol_ms = int((time.perf_counter() - pol_t0) * 1000)

            # Tier 3: Local SQLite player cache fuzzy fallback
            if matched is None and cached_candidates:
                top_c = cached_candidates[0]
                matched = ClanMemberMatch(
                    tag=top_c.tag,
                    name=top_c.name,
                    trophies=top_c.trophies,
                    clan_name=top_c.clan_name or "Локальный кэш",
                    clan_tag=top_c.clan_tag,
                    match_score=best_nickname_similarity(opponent_name, top_c.name),
                )
                source = "Кэш игроков"

            # Tier 4: Direct name search on RoyaleAPI using clean punctuation-stripped base + Latin fallback
            royaleapi_blocked = False
            royaleapi_found: Optional[int] = None
            if matched is None:
                rapi_t0 = time.perf_counter()
                weak_backup: Optional[dict[str, str]] = None
                rapi_cands, royaleapi_blocked = await self._search_royaleapi_by_name(client, clean_search_base)
                royaleapi_ms = int((time.perf_counter() - rapi_t0) * 1000)
                if not royaleapi_blocked:
                    royaleapi_found = len(rapi_cands)
                    if rapi_cands:
                        best_rapi = pick_best_royaleapi_candidate(opponent_name, clan_name, rapi_cands)
                        if best_rapi is not None:
                            is_weak_wrong_clan = (
                                bool(clan_name)
                                and bool(latin_fallbacks)
                                and _soft_clan_sim(clan_name, best_rapi.get("clan_name", "")) < 0.50
                            )
                            if is_weak_wrong_clan:
                                weak_backup = best_rapi
                            else:
                                matched = ClanMemberMatch(
                                    tag=best_rapi["tag"],
                                    name=best_rapi["name"] or opponent_name,
                                    trophies=trophies or 0,
                                    clan_name=best_rapi["clan_name"] or clan_name,
                                    clan_tag="",
                                    match_score=0.90,
                                )
                                source = "RoyaleAPI"

                if matched is None and not royaleapi_blocked and latin_fallbacks:
                    for latin_q in latin_fallbacks:
                        fb_cands, fb_blocked = await self._search_royaleapi_by_name(client, latin_q)
                        royaleapi_ms = int((time.perf_counter() - rapi_t0) * 1000)
                        if fb_blocked:
                            royaleapi_blocked = True
                            break
                        royaleapi_found = (royaleapi_found or 0) + len(fb_cands)
                        if fb_cands:
                            fb_best = pick_best_royaleapi_candidate(latin_q, clan_name, fb_cands)
                            if fb_best is not None:
                                accept = weak_backup is None or _soft_clan_sim(
                                    clan_name, fb_best.get("clan_name", "")
                                ) >= 0.65
                                if accept:
                                    matched = ClanMemberMatch(
                                        tag=fb_best["tag"],
                                        name=fb_best["name"] or latin_q,
                                        trophies=trophies or 0,
                                        clan_name=fb_best["clan_name"] or clan_name,
                                        clan_tag="",
                                        match_score=0.90,
                                    )
                                    source = "RoyaleAPI (LAT)"
                                    break
                    if matched is None and weak_backup is not None:
                        matched = ClanMemberMatch(
                            tag=weak_backup["tag"],
                            name=weak_backup["name"] or opponent_name,
                            trophies=trophies or 0,
                            clan_name=weak_backup["clan_name"] or clan_name,
                            clan_tag="",
                            match_score=0.90,
                        )
                        source = "RoyaleAPI"

            timing_line = format_stage_timings(
                ocr_ms=ocr_duration_ms,
                clans_ms=clans_ms,
                pol_ms=pol_ms,
                royaleapi_ms=royaleapi_ms,
                ocr_model=scan.model_used or None,
                clans_checked=len(checked_clan_tags) if clans_ms is not None else None,
                royaleapi_found=royaleapi_found if (matched is None and not royaleapi_blocked) else None,
            )

            if matched is None:
                n_clans = len(checked_clan_tags)
                diag_parts: list[str] = []
                if clan_api_error:
                    diag_parts.append(clan_api_error)
                elif clan_zero_api_results and clan_name:
                    diag_parts.append(f"API вернул 0 кланов по запросу «{clan_name}» [{script_tag}]")
                elif clan_name:
                    diag_parts.append(f"Клан «{clan_name}» [{script_tag}] • проверено {n_clans} кланов")
                else:
                    diag_parts.append(f"Ник «{opponent_name}» [{script_tag}] • без клана")
                if royaleapi_blocked:
                    diag_parts.append("RoyaleAPI под защитой (откройте в браузере)")
                if timing_line:
                    diag_parts.append(timing_line)
                diag = " • ".join(diag_parts)

                if clan_name or clan_api_error or royaleapi_blocked:
                    nf_res = {
                        "status": "not_found_in_clans",
                        "searched_name": opponent_name,
                        "searched_clan": clan_name,
                        "clans_checked": n_clans,
                        "script_tag": script_tag,
                        "royale_api_url": rapi_url,
                        "royale_api_blocked": royaleapi_blocked,
                        "timings": timing_line,
                        "reason": diag,
                    }
                    if not clan_api_error:
                        self._dedup_cache[dedup_key] = (nf_res, time.time())
                    return nf_res

                reason = (
                    f"Игрок «{opponent_name}» ({medals} мед.) не найден в PoL (±{POL_MEDAL_TOLERANCE}) и кэше. {diag}"
                    if medals is not None
                    else f"Игрок «{opponent_name}» без клана и медалей — вне топа или ИИ-бот. {diag}"
                )
                bot_res = {
                    "status": "bot",
                    "reason": reason,
                    "royale_api_url": rapi_url,
                    "clans_checked": n_clans,
                    "timings": timing_line,
                }
                self._dedup_cache[dedup_key] = (bot_res, time.time())
                return bot_res

            found_res = await self._build_found(
                client, base_url, clean_token, matched, mode, medals, source
            )
            found_res["clans_checked"] = len(checked_clan_tags)
            found_res["timings"] = timing_line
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
        enriched = match.model_copy(
            update={
                "name": profile.name,
                "trophies": profile.trophies,
                "clan_name": profile.clan_name or match.clan_name,
                "clan_tag": profile.clan_tag or match.clan_tag,
            }
        )
        return {
            "status": "found",
            "match": enriched,
            "profile": profile,
            "decks": decks,
            "last_battle_time": last_bt,
            "search_source": source,
        }
