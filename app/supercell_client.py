from __future__ import annotations

import asyncio
from typing import Any, Optional
from urllib.parse import quote

import httpx

from .deck_parser import parse_decks_for_mode, parse_player_profile
from .fuzzy_matcher import find_best_member_match, rank_clans, score_player_match
from .models import ClanCandidate, ClanMemberMatch, DeckInfo, GameMode, PlayerProfile

DEFAULT_SUPERCELL_BASE_URL = "https://proxy.royaleapi.dev/v1"


def normalize_tag(raw: str) -> str:
    cleaned = raw.strip().upper().replace(" ", "")
    if not cleaned:
        return ""
    return cleaned if cleaned.startswith("#") else f"#{cleaned}"


class SupercellClient:
    def __init__(self, timeout: float = 15.0) -> None:
        self._timeout = timeout

    def _headers(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token.strip()}",
            "Accept": "application/json",
        }

    def _base(self, base_url: str) -> str:
        return (base_url or DEFAULT_SUPERCELL_BASE_URL).strip().rstrip("/")

    async def get_player_profile(
        self, client: httpx.AsyncClient, base_url: str, token: str, player_tag: str
    ) -> PlayerProfile:
        encoded = quote(normalize_tag(player_tag), safe="")
        resp = await client.get(f"{self._base(base_url)}/players/{encoded}", headers=self._headers(token))
        if resp.status_code != 200:
            raise RuntimeError(f"Supercell /players HTTP {resp.status_code}: {resp.text[:160]}")
        return parse_player_profile(resp.json())

    async def get_player_battlelog(
        self, client: httpx.AsyncClient, base_url: str, token: str, player_tag: str
    ) -> list[dict[str, Any]]:
        encoded = quote(normalize_tag(player_tag), safe="")
        resp = await client.get(
            f"{self._base(base_url)}/players/{encoded}/battlelog", headers=self._headers(token)
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Supercell /battlelog HTTP {resp.status_code}: {resp.text[:160]}")
        data = resp.json()
        return data if isinstance(data, list) else []

    async def fetch_player_with_decks(
        self,
        base_url: str,
        token: str,
        player_tag: str,
        mode: GameMode,
    ) -> tuple[PlayerProfile, list[DeckInfo]]:
        clean_token = token.strip()
        if not clean_token:
            raise ValueError("Не указан Supercell API Token")
        tag = normalize_tag(player_tag)
        if not tag:
            raise ValueError("Не указан тег игрока")

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            profile, battlelog = await asyncio.gather(
                self.get_player_profile(client, base_url, clean_token, tag),
                self.get_player_battlelog(client, base_url, clean_token, tag),
            )
            decks = parse_decks_for_mode(battlelog, mode, profile)
            return profile, decks

    async def search_clans(
        self, client: httpx.AsyncClient, base_url: str, token: str, clan_name: str, limit: int = 15
    ) -> list[ClanCandidate]:
        resp = await client.get(
            f"{self._base(base_url)}/clans",
            params={"name": clan_name.strip(), "limit": limit},
            headers=self._headers(token),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Supercell /clans HTTP {resp.status_code}: {resp.text[:160]}")
        items = resp.json().get("items") or []
        out: list[ClanCandidate] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            out.append(
                ClanCandidate(
                    tag=str(item.get("tag") or ""),
                    name=str(item.get("name") or ""),
                    members_count=int(item.get("members") or 0),
                    clan_score=int(item.get("clanScore") or 0),
                )
            )
        return out

    async def _get_clan_members(
        self, client: httpx.AsyncClient, base_url: str, token: str, clan_tag: str
    ) -> list[dict[str, Any]]:
        encoded = quote(normalize_tag(clan_tag), safe="")
        try:
            resp = await client.get(
                f"{self._base(base_url)}/clans/{encoded}/members",
                headers=self._headers(token),
            )
            if resp.status_code != 200:
                return []
            items = resp.json().get("items")
            return items if isinstance(items, list) else []
        except Exception:
            return []

    async def find_opponent_by_clan_bridge(
        self,
        base_url: str,
        token: str,
        opponent_name: str,
        clan_name: str,
        opponent_trophies: Optional[int],
        mode: GameMode,
    ) -> dict[str, Any]:
        """
        Parallel clan-bridge search:
        1. GET /clans?name=...&limit=15
        2. Rank top 10 clans by name similarity + member count
        3. Fetch /clans/{tag}/members in parallel (asyncio.gather)
        4. Fuzzy match opponent nickname + length + trophy proximity
        5. Fetch /players/{tag} and /players/{tag}/battlelog in parallel
        """
        clean_token = token.strip()
        if not clean_token:
            raise ValueError("Не указан Supercell API Token")

        if not clan_name.strip():
            return {
                "found": False,
                "reason": f"Игрок «{opponent_name}» без клана — вероятно, серверный ИИ-бот (или скрыт клан).",
            }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            raw_clans = await self.search_clans(client, base_url, clean_token, clan_name, limit=15)
            top_clans = rank_clans(clan_name, raw_clans, limit=10)
            if not top_clans:
                return {
                    "found": False,
                    "reason": f"Клан «{clan_name}» не найден в Supercell API — вероятно, серверный ИИ-бот.",
                }

            member_lists = await asyncio.gather(
                *(self._get_clan_members(client, base_url, clean_token, c.tag) for c in top_clans)
            )

            candidates: list[ClanMemberMatch] = []
            for clan, members in zip(top_clans, member_lists):
                for m in members:
                    if not isinstance(m, dict):
                        continue
                    m_name = str(m.get("name") or "")
                    m_tag = str(m.get("tag") or "")
                    m_trophies = int(m.get("trophies") or 0)
                    score = score_player_match(
                        target_name=opponent_name,
                        target_trophies=opponent_trophies,
                        member_name=m_name,
                        member_trophies=m_trophies,
                        clan_similarity=clan.similarity_score,
                    )
                    candidates.append(
                        ClanMemberMatch(
                            tag=m_tag,
                            name=m_name,
                            trophies=m_trophies,
                            clan_name=clan.name,
                            clan_tag=clan.tag,
                            match_score=score,
                        )
                    )

            best = find_best_member_match(opponent_name, opponent_trophies, candidates)
            if best is None:
                return {
                    "found": False,
                    "reason": (
                        f"Игрок «{opponent_name}» не найден среди {len(top_clans)} подходящих кланов "
                        f"«{clan_name}» — скорее всего, это серверный ИИ-бот."
                    ),
                }

            profile, battlelog = await asyncio.gather(
                self.get_player_profile(client, base_url, clean_token, best.tag),
                self.get_player_battlelog(client, base_url, clean_token, best.tag),
            )
            decks = parse_decks_for_mode(battlelog, mode, profile)
            return {
                "found": True,
                "match": best,
                "profile": profile,
                "decks": decks,
            }
