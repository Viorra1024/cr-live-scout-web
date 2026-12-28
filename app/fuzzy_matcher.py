from __future__ import annotations

import re
from typing import Optional

from .models import ClanCandidate, ClanMemberMatch

_WS_RE = re.compile(r"[\s\u200B-\u200D\uFEFF]+")


def normalize_for_match(raw: str) -> str:
    return _WS_RE.sub("", raw.strip().lower())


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
) -> list[ClanCandidate]:
    scored: list[ClanCandidate] = []
    for clan in raw_clans:
        if clan.members_count <= 0:
            continue
        name_sim = string_similarity(target_clan_name, clan.name)
        member_factor = min(max(clan.members_count, 0), 50) / 50.0
        combined = name_sim * 0.78 + member_factor * 0.22
        scored.append(clan.model_copy(update={"similarity_score": combined}))

    scored.sort(
        key=lambda c: (c.similarity_score, c.members_count, c.clan_score),
        reverse=True,
    )
    return scored[:limit]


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
    if len_diff == 0:
        length_bonus = 0.12
    elif len_diff == 1:
        length_bonus = 0.06
    elif len_diff == 2:
        length_bonus = 0.02
    else:
        length_bonus = 0.0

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
