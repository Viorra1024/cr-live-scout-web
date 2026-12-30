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
    "М": "M", "м": "m",
    "О": "O", "о": "o",
    "Р": "P", "р": "p",
    "Т": "T",
    "Х": "X", "х": "x",
}

_CYRILLIC_TO_LATIN_VISUAL = {
    "А": "A", "а": "a",
    "В": "B", "в": "b",
    "С": "C", "с": "c",
    "Е": "E", "е": "e",
    "Ё": "E", "ё": "e",
    "Н": "H", "н": "h",
    "І": "I", "і": "i",
    "К": "K", "к": "k",
    "М": "M", "м": "m",
    "О": "O", "о": "o",
    "Р": "P", "р": "p",
    "Т": "T", "т": "t",
    "Х": "X", "х": "x",
    "У": "Y", "у": "y",
    "И": "U", "и": "u",
    "П": "N", "п": "n",
}

_LATIN_TO_CYRILLIC_VISUAL = {
    "A": "А", "a": "а",
    "B": "В", "b": "в",
    "C": "С", "c": "с",
    "E": "Е", "e": "е",
    "H": "Н", "h": "н",
    "K": "К", "k": "к",
    "M": "М", "m": "м",
    "O": "О", "o": "о",
    "P": "Р", "p": "р",
    "T": "Т", "t": "т",
    "X": "Х", "x": "х",
    "Y": "У", "y": "у",
    "U": "И", "u": "и",
    "I": "И", "i": "и",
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


def latinize_cyrillic_lookalikes(raw: str, i_as_i: bool = False) -> str:
    out: list[str] = []
    for ch in raw:
        if i_as_i and ch == "и":
            out.append("i")
        elif i_as_i and ch == "И":
            out.append("I")
        else:
            out.append(_CYRILLIC_TO_LATIN_VISUAL.get(ch, ch))
    return "".join(out)


def latin_to_cyrillic_lookalike(raw: str) -> Optional[str]:
    if not any(_is_latin(ch) for ch in raw):
        return None
    changed = False
    out: list[str] = []
    for ch in raw:
        mapped = _LATIN_TO_CYRILLIC_VISUAL.get(ch)
        if mapped is not None:
            out.append(mapped)
            changed = True
        else:
            out.append(ch)
    return "".join(out) if changed else None


def normalize_clan_name(raw: str) -> str:
    """Soft clan-name normalization: lowercase, no spaces/special chars, homoglyphs unified."""
    return "".join(ch for ch in normalize_for_match(raw) if ch.isalnum())


def is_explicit_no_clan(raw_clan: str) -> bool:
    norm = (raw_clan or "").strip().lower()
    return norm in ("", "no clan", "noclan", "без клана", "none", "-", "—")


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


def build_clan_prefix_fallback_variants(clan_name: str) -> list[str]:
    """Secondary fallback clan queries (alphanumeric-stripped and first 4-5 chars) when /clans returns 0 results."""
    base = normalize_homoglyphs(clan_name).strip()
    if not base:
        return []
    variants: list[str] = []
    clean_alnum = re.sub(r"[^\w\s]+", "", base).replace("_", "").strip()
    if len(clean_alnum) >= 3 and clean_alnum.lower() != base.lower():
        variants.append(clean_alnum)
    src = clean_alnum if len(clean_alnum) >= 4 else base
    for length in (5, 4):
        if len(src) > length:
            cand = src[:length].strip()
            if len(cand) >= 3 and cand != base and cand not in variants:
                variants.append(cand)
    return variants


_EDGE_PUNCT = "._-', "


def strip_edge_punctuation(raw: str) -> str:
    """Strips trailing/leading '.', '_', '-', '\'', ',', and spaces from a nickname."""
    return normalize_homoglyphs(raw).strip(_EDGE_PUNCT)


def build_latin_fallback_queries(raw: str) -> list[str]:
    """
    Generates clean Latin fallback queries when OCR returned Cyrillic lookalikes
    (e.g. "Мами" -> ["Mamu", "Mami"]), returning [] for genuine Russian words (e.g. "Волки").
    """
    base = strip_edge_punctuation(raw)
    if len(base) < 2:
        base = (raw or "").strip()
    if not base or not any(_is_cyrillic(ch) for ch in base):
        return []
    v1 = latinize_cyrillic_lookalikes(base, i_as_i=False)
    v2 = latinize_cyrillic_lookalikes(base, i_as_i=True)
    return [
        v for v in dict.fromkeys([v1, v2])
        if v and v != base and not any(_is_cyrillic(ch) for ch in v)
    ]


def build_nickname_variants(raw_name: str) -> list[str]:
    """
    Returns nickname variants for OCR punctuation and Cyrillic/Latin lookalike resilience:
    1) original normalized ("iaagooabee.")
    2) stripped edge punctuation ("iaagooabee")
    3) trailing '.' <-> '_' swap ("iaagooabee_")
    4) if Cyrillic letters are present, Latinized lookalike variants (e.g. "Мами" -> "Mamu", "Mami")
    """
    norm = normalize_homoglyphs(raw_name).strip()
    if not norm:
        return []
    variants: list[str] = [norm]
    stripped = strip_edge_punctuation(norm)
    if stripped and stripped not in variants:
        variants.append(stripped)
    if norm.endswith("."):
        dot_to_under = norm[:-1] + "_"
        if dot_to_under.strip() and dot_to_under not in variants:
            variants.append(dot_to_under)
    elif norm.endswith("_"):
        under_to_dot = norm[:-1] + "."
        if under_to_dot.strip() and under_to_dot not in variants:
            variants.append(under_to_dot)
    if any(_is_cyrillic(ch) for ch in norm):
        base_variants = list(variants)
        for v in base_variants:
            lat_u = latinize_cyrillic_lookalikes(v, i_as_i=False)
            if lat_u != v and lat_u not in variants:
                variants.append(lat_u)
            lat_i = latinize_cyrillic_lookalikes(v, i_as_i=True)
            if lat_i != v and lat_i not in variants:
                variants.append(lat_i)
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


def best_nickname_similarity(target_name: str, candidate_name: str) -> float:
    """Maximum similarity across all punctuation and Cyrillic/Latin lookalike variants symmetrically."""
    target_variants = build_nickname_variants(target_name)
    cand_variants = build_nickname_variants(candidate_name)
    if not target_variants or not cand_variants:
        return 0.0
    return max(string_similarity(tv, cv) for tv in target_variants for cv in cand_variants)


def rank_clans(
    target_clan_name: str,
    raw_clans: list[ClanCandidate],
    limit: int = 10,
    min_members: int = 1,
) -> list[ClanCandidate]:
    """
    Two-wave clan ranking: exactMatch -> similarity bucket -> clanScore -> membersCount.
    Uses soft clan normalization and falls back to ALL raw_clans if min_members leaves 0 results.
    """
    if not raw_clans:
        return []
    norm_target = normalize_for_match(target_clan_name)
    soft_target = normalize_clan_name(target_clan_name)
    filtered = [c for c in raw_clans if c.members_count >= min_members]
    pool = filtered if filtered else raw_clans
    scored: list[ClanCandidate] = []
    for clan in pool:
        soft_clan = normalize_clan_name(clan.name)
        name_sim = max(
            string_similarity(target_clan_name, clan.name),
            string_similarity(soft_target, soft_clan) if (soft_target and soft_clan) else 0.0,
        )
        member_factor = min(max(clan.members_count, 0), 50) / 50.0
        combined = name_sim * 0.78 + member_factor * 0.22
        scored.append(clan.model_copy(update={"similarity_score": combined}))

    scored.sort(
        key=lambda c: (
            1
            if (
                (norm_target and normalize_for_match(c.name) == norm_target)
                or (soft_target and normalize_clan_name(c.name) == soft_target)
            )
            else 0,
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
    member_norm_variants = {
        normalize_for_match(v)
        for v in build_nickname_variants(match.name)
        if normalize_for_match(v)
    }
    exact_hit = any(
        normalize_for_match(v) in member_norm_variants
        for v in build_nickname_variants(target_name)
        if normalize_for_match(v)
    )
    if not exact_hit:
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

    name_sim = best_nickname_similarity(target_name, member_name)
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
    raw_name_sim = best_nickname_similarity(target_name, best.name)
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
        name_sim = best_nickname_similarity(target_name, entry.name)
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
