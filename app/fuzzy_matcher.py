from __future__ import annotations

import re
from typing import Optional

from .models import ClanCandidate, ClanMemberMatch, PolLeaderboardEntry

_WS_RE = re.compile(r"[\s\u200B-\u200D\uFEFF]+")
_CYRILLIC_HOMOGLYPHS = {
    "А": "A", "а": "a",
    "В": "B",
    "С": "C", "с": "c",
    "Е": "E", "е": "e",
    "Н": "H",
    "К": "K", "к": "k",
    "М": "M",
    "О": "O", "о": "o",
    "Р": "P", "р": "p",
    "Т": "T",
    "Х": "X", "х": "x",
}


def _is_cyrillic(ch: str) -> bool:
    return "\u0400" <= ch <= "\u04FF"


def _is_latin(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def normalize_homoglyphs(raw: str) -> str:
    """Replaces Cyrillic homoglyphs with Latin ASCII for Latin/mixed/ambiguous strings (e.g. Р.Е.К.К.А -> P.E.K.K.A)."""
    trimmed = (raw or "").strip()
    if not trimmed:
        return ""
    has_latin = any(_is_latin(ch) for ch in trimmed)
    has_unambiguous_cyr = any(_is_cyrillic(ch) and ch not in _CYRILLIC_HOMOGLYPHS for ch in trimmed)
    if has_unambiguous_cyr and not has_latin:
        return trimmed
    return "".join(_CYRILLIC_HOMOGLYPHS.get(ch, ch) for ch in trimmed)


def detect_script_tag(raw: str, normalized: str) -> str:
    if (raw or "").strip() != (normalized or "").strip():
        return "MIX→LAT"
    has_lat = any(_is_latin(ch) for ch in normalized)
    has_cyr = any(_is_cyrillic(ch) for ch in normalized)
    if has_lat and has_cyr:
        return "MIX"
    if has_lat:
        return "LAT"
    if has_cyr:
        return "CYR"
    return "SYM"


def build_clan_search_variants(clan_name: str) -> list[str]:
    base = (clan_name or "").strip()
    if not base:
        return []
    variants: list[str] = [base]
    if "." in base or "·" in base:
        if not base.endswith("."):
            variants.append(f"{base}.")
        else:
            no_trail = base.rstrip(".")
            if len(no_trail) >= 3 and no_trail not in variants:
                variants.append(no_trail)
        no_dots = base.replace(".", "").replace("·", "").strip()
        if len(no_dots) >= 3 and no_dots not in variants:
            variants.append(no_dots)
    return variants


def normalize_for_match(raw: str) -> str:
    return _WS_RE.sub("", normalize_homoglyphs(raw).lower())


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    curr = [0] * (len(b) + 1)
    for i, ch_a in enumerate(a, start=1):
        curr[0] = i
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[-1]


def string_similarity(a: str, b: str) -> float:
    na = normalize_for_match(a)
    nb = normalize_for_match(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    max_len = max(len(na), len(nb))
    dist = levenshtein_distance(na, nb)
    base_sim = 1.0 - (dist / max_len)
    contains_bonus = 0.08 if (na in nb or nb in na) else 0.0
    return max(0.0, min(1.0, base_sim + contains_bonus))


def rank_clans(
    target_clan_name: str,
    raw_clans: list[ClanCandidate],
    limit: int = 10,
    min_members: int = 1,
) -> list[ClanCandidate]:
    """
    Two-wave clan ranking: exactMatch -> similarity bucket -> clanScore -> membersCount.
    For high leagues callers pass min_members=10 to filter out dead/tiny clans.
    """
    norm_target = normalize_for_match(target_clan_name)
    scored: list[ClanCandidate] = []
    for clan in raw_clans:
        if clan.members_count < min_members:
            continue
        name_sim = string_similarity(target_clan_name, clan.name)
        member_factor = min(max(clan.members_count, 0), 50) / 50.0
        combined = name_sim * 0.78 + member_factor * 0.22
        scored.append(clan.model_copy(update={"similarity_score": combined}))

    scored.sort(
        key=lambda c: (
            1 if (norm_target and normalize_for_match(c.name) == norm_target) else 0,
            int(c.similarity_score * 20),
            c.clan_score,
            c.members_count,
            c.similarity_score,
        ),
        reverse=True,
    )
    return scored[:limit]


def is_confident_wave1_match(
    target_name: str,
    target_trophies: Optional[int],
    match: Optional[ClanMemberMatch],
) -> bool:
    if match is None:
        return False
    if normalize_for_match(target_name) != normalize_for_match(match.name):
        return False
    if target_trophies and target_trophies > 0 and match.trophies > 0:
        return abs(target_trophies - match.trophies) <= 300
    return True


def score_player_match(
    target_name: str,
    target_trophies: Optional[int],
    member_name: str,
    member_trophies: int,
    clan_similarity: float,
) -> float:
    n_target = normalize_for_match(target_name)
    n_member = normalize_for_match(member_name)
    if not n_target or not n_member:
        return 0.0

    name_sim = string_similarity(n_target, n_member)
    len_diff = abs(len(n_target) - len(n_member))
    length_bonus = 0.12 if len_diff == 0 else 0.06 if len_diff == 1 else 0.02 if len_diff == 2 else 0.0

    trophy_bonus = 0.0
    if target_trophies is not None and target_trophies > 0:
        diff = abs(target_trophies - member_trophies)
        if diff <= 35:
            trophy_bonus = 0.14
        elif diff <= 100:
            trophy_bonus = 0.09
        elif diff <= 250:
            trophy_bonus = 0.04
        elif diff <= 500:
            trophy_bonus = 0.01
        else:
            trophy_bonus = -0.05

    clan_bonus = max(0.0, min(0.08, clan_similarity * 0.08))
    return max(0.0, min(1.25, name_sim * 0.80 + length_bonus + trophy_bonus + clan_bonus))


def find_best_member_match(
    target_name: str,
    target_trophies: Optional[int],
    candidates: list[ClanMemberMatch],
    min_acceptable_score: float = 0.62,
) -> Optional[ClanMemberMatch]:
    if not candidates:
        return None

    def sort_key(m: ClanMemberMatch) -> tuple[float, int]:
        trophy_tie = -abs(target_trophies - m.trophies) if (target_trophies and target_trophies > 0) else 0
        return (m.match_score, trophy_tie)

    best = max(candidates, key=sort_key)
    raw_name_sim = string_similarity(target_name, best.name)
    if best.match_score >= min_acceptable_score and raw_name_sim >= 0.50:
        return best
    return None


def find_best_pol_leaderboard_match(
    target_name: str,
    target_medals: int,
    entries: list[PolLeaderboardEntry],
    medal_tolerance: int = 60,
) -> Optional[ClanMemberMatch]:
    if not target_name.strip() or not entries:
        return None
    n_target = normalize_for_match(target_name)
    window: list[ClanMemberMatch] = []
    for entry in entries:
        medal_diff = abs(entry.elo_rating - target_medals)
        if medal_diff > medal_tolerance:
            continue
        name_sim = string_similarity(target_name, entry.name)
        len_diff = abs(len(n_target) - len(normalize_for_match(entry.name)))
        len_bonus = 0.12 if len_diff == 0 else 0.06 if len_diff == 1 else 0.0
        medal_bonus = 0.16 if medal_diff <= 15 else 0.11 if medal_diff <= 35 else 0.05
        score = max(0.0, min(1.25, name_sim * 0.80 + len_bonus + medal_bonus))
        window.append(
            ClanMemberMatch(
                tag=entry.tag,
                name=entry.name,
                trophies=entry.elo_rating,
                clan_name=entry.clan_name or "Без клана (PoL)",
                clan_tag=entry.clan_tag,
                match_score=score,
            )
        )
    return find_best_member_match(target_name, target_medals, window, min_acceptable_score=0.64)
