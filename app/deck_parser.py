from __future__ import annotations

from typing import Any, Optional

from .models import CardInfo, DeckInfo, GameMode, PlayerProfile, format_battle_age

WAR_BATTLE_TYPES = {
    "riverRacePvP",
    "riverRaceDuel",
    "riverRaceDuelColosseum",
    "boatBattle",
}
LADDER_BATTLE_TYPES = {"PvP", "trail"}
PATH_OF_LEGEND_TYPES = {"pathOfLegend", "ranked"}
TOURNAMENT_TYPES = {"tournament", "globalTournament"}
CHALLENGE_TYPES = {
    "challenge",
    "grandChallenge",
    "classicChallenge",
    "tournament",
    "globalTournament",
    "friendly",
    "draftChallenge",
    "suddenDeath",
    "touchdown",
}

PRIMARY_WIN_CONDITIONS = [
    "Hog Rider", "Balloon", "Royal Giant", "Goblin Barrel", "Golem",
    "Lava Hound", "Graveyard", "X-Bow", "Mortar", "Electro Giant",
    "Goblin Giant", "Giant", "Elixir Golem", "Ram Rider", "Battle Ram",
    "Royal Hogs", "Wall Breakers", "Goblin Drill", "Three Musketeers",
    "Sparky", "Miner", "Skeleton Barrel", "Rune Giant", "Suspicious Bush",
    "P.E.K.K.A", "Mega Knight", "Rocket",
]


def _fallback_elixir_cost(name: str) -> int:
    low = name.lower()
    if low in ("mirror", "skeletons", "ice spirit", "fire spirit", "electro spirit", "heal spirit"):
        return 1
    if low == "three musketeers":
        return 9
    if low == "golem":
        return 8
    if low in ("electro giant", "lava hound", "p.e.k.k.a", "mega knight", "royal recruits"):
        return 7
    if low in ("elixir collector", "royal giant", "x-bow", "sparky", "giant skeleton", "goblin giant"):
        return 6
    return 4


def _card_unique_key(card: CardInfo) -> str:
    return str(card.id) if card.id > 0 else card.name.strip().lower()


def parse_cards_array(cards_arr: list[dict[str, Any]]) -> list[CardInfo]:
    cards: list[CardInfo] = []
    for idx, c in enumerate(cards_arr):
        if not isinstance(c, dict):
            continue
        icon_urls = c.get("iconUrls") or {}
        medium_url = str(icon_urls.get("medium") or "").strip()
        evo_url = str(icon_urls.get("evolutionMedium") or "").strip() or None
        hero_url = (
            str(icon_urls.get("heroMedium") or "").strip()
            or str(icon_urls.get("championMedium") or "").strip()
            or None
        )
        name = str(c.get("name") or "Card")
        raw_elixir = c.get("elixirCost")
        elixir = int(raw_elixir) if isinstance(raw_elixir, (int, float)) else _fallback_elixir_cost(name)
        elixir = max(1, elixir)

        level = int(c.get("level") or 11)
        max_level = int(c.get("maxLevel") or 14)
        evo_level = int(c.get("evolutionLevel") or 0)
        max_evo_level = int(c.get("maxEvolutionLevel") or 0)
        rarity = str(c.get("rarity") or "")
        card_id = int(c.get("id") or abs(hash(name)))

        form = CardInfo.resolve_form(
            evolution_level=evo_level,
            rarity=rarity,
            evo_icon_url=evo_url,
            hero_icon_url=hero_url,
            slot_index=idx,
        )
        effective_icon = CardInfo.resolve_effective_icon(form, medium_url, evo_url, hero_url)
        normalized_level = level + (14 - max_level) if 1 <= max_level <= 14 else level

        cards.append(
            CardInfo(
                id=card_id,
                name=name,
                level=level,
                max_level=max_level,
                evolution_level=evo_level,
                max_evolution_level=max_evo_level,
                rarity=rarity,
                elixir_cost=elixir,
                icon_url=medium_url,
                evo_icon_url=evo_url,
                hero_icon_url=hero_url,
                slot_index=idx,
                card_form=form,
                effective_icon_url=effective_icon,
                normalized_level=normalized_level,
            )
        )
    return cards


def detect_win_condition(cards: list[CardInfo]) -> str:
    lower_names = {c.name.lower() for c in cards}
    found = [wc for wc in PRIMARY_WIN_CONDITIONS if wc.lower() in lower_names]
    if not found:
        return "Контроль / Бриджспам"
    if len(found) == 1:
        return found[0]
    return " + ".join(found[:2])


def build_deck_info(
    cards: list[CardInfo],
    source_label: str,
    battle_time: Optional[str],
) -> DeckInfo:
    sorted_keys = sorted(_card_unique_key(c) for c in cards)
    deck_id = "|".join(sorted_keys)
    avg = round(sum(c.elixir_cost for c in cards) / len(cards), 1) if cards else 0.0
    return DeckInfo(
        id=deck_id,
        cards=cards,
        avg_elixir=avg,
        win_condition=detect_win_condition(cards),
        source_label=source_label,
        battle_time=battle_time,
        battle_age=format_battle_age(battle_time),
    )


def parse_player_profile(data: dict[str, Any]) -> PlayerProfile:
    clan = data.get("clan") if isinstance(data.get("clan"), dict) else None
    current_deck_arr = data.get("currentDeck")
    current_deck: Optional[DeckInfo] = None
    if isinstance(current_deck_arr, list) and len(current_deck_arr) == 8:
        cards = parse_cards_array(current_deck_arr)
        if len(cards) == 8:
            current_deck = build_deck_info(cards, "Текущая колода профиля", None)

    trophies = int(data.get("trophies") or 0)
    return PlayerProfile(
        tag=str(data.get("tag") or ""),
        name=str(data.get("name") or "Unknown"),
        trophies=trophies,
        best_trophies=int(data.get("bestTrophies") or trophies),
        clan_name=(str(clan.get("name")).strip() or None) if clan and clan.get("name") else None,
        clan_tag=(str(clan.get("tag")).strip() or None) if clan and clan.get("tag") else None,
        current_deck=current_deck,
    )


def extract_latest_battle_time(battlelog: list[dict[str, Any]]) -> Optional[str]:
    for b in battlelog:
        if isinstance(b, dict):
            bt = str(b.get("battleTime") or "").strip()
            if bt:
                return bt
    return None


def enforce_32_card_rule(ordered_candidates: list[DeckInfo]) -> list[DeckInfo]:
    """Strict 32-unique-cards rule: max 4 war decks, zero card overlap across decks."""
    selected: list[DeckInfo] = []
    used_card_keys: set[str] = set()
    seen_deck_ids: set[str] = set()

    for deck in ordered_candidates:
        if len(selected) >= 4:
            break
        if len(deck.cards) != 8 or deck.id in seen_deck_ids:
            continue
        deck_keys = [_card_unique_key(c) for c in deck.cards]
        if len(set(deck_keys)) != 8:
            continue
        if any(k in used_card_keys for k in deck_keys):
            continue
        seen_deck_ids.add(deck.id)
        used_card_keys.update(deck_keys)
        selected.append(deck)
    return selected


def extract_strict_war_decks(battlelog: list[dict[str, Any]]) -> list[DeckInfo]:
    candidates: list[DeckInfo] = []
    for battle in battlelog:
        if not isinstance(battle, dict):
            continue
        btype = str(battle.get("type") or "")
        if btype not in WAR_BATTLE_TYPES:
            continue
        battle_time = str(battle.get("battleTime") or "").strip() or None
        team = battle.get("team")
        if not isinstance(team, list) or not team or not isinstance(team[0], dict):
            continue
        player_entry = team[0]

        if btype in ("riverRaceDuel", "riverRaceDuelColosseum"):
            label = "КВ Дуэль"
        elif btype == "boatBattle":
            label = "Атака корабля КВ"
        else:
            label = "КВ 1v1"

        rounds = player_entry.get("rounds")
        if isinstance(rounds, list) and rounds:
            for r_idx, round_obj in enumerate(rounds):
                if not isinstance(round_obj, dict):
                    continue
                cards_arr = round_obj.get("cards")
                if isinstance(cards_arr, list):
                    cards = parse_cards_array(cards_arr)
                    if len(cards) == 8:
                        candidates.append(build_deck_info(cards, f"{label} (Раунд {r_idx + 1})", battle_time))
        else:
            cards_arr = player_entry.get("cards")
            if isinstance(cards_arr, list):
                cards = parse_cards_array(cards_arr)
                if len(cards) == 8:
                    candidates.append(build_deck_info(cards, label, battle_time))

    return enforce_32_card_rule(candidates)


def merge_war_decks_with_cache(fresh: list[DeckInfo], cached: list[DeckInfo]) -> list[DeckInfo]:
    return enforce_32_card_rule(fresh + cached)


def _extract_mode_decks(
    battlelog: list[dict[str, Any]],
    allowed_types: set[str],
    mode_label: str,
    substring_matches: tuple[str, ...] = (),
    any_1v1: bool = False,
    label_is_exact_badge: bool = False,
) -> list[DeckInfo]:
    result: list[DeckInfo] = []
    seen_ids: set[str] = set()

    for battle in battlelog:
        if not isinstance(battle, dict):
            continue
        btype = str(battle.get("type") or "")
        btype_low = btype.lower()

        if any_1v1:
            team = battle.get("team")
            opp = battle.get("opponent")
            if not isinstance(team, list) or len(team) != 1:
                continue
            if isinstance(opp, list) and len(opp) != 1:
                continue
            if "2v2" in btype_low or "duo" in btype_low:
                continue
        else:
            matches = (btype in allowed_types) or any(sub in btype_low for sub in substring_matches)
            if not matches:
                continue

        battle_time = str(battle.get("battleTime") or "").strip() or None
        team = battle.get("team")
        if not isinstance(team, list) or not team or not isinstance(team[0], dict):
            continue
        cards_arr = team[0].get("cards")
        if not isinstance(cards_arr, list):
            continue
        cards = parse_cards_array(cards_arr)
        if len(cards) == 8:
            label = mode_label if label_is_exact_badge else f"{mode_label} ({btype})"
            deck = build_deck_info(cards, label, battle_time)
            if deck.id not in seen_ids:
                seen_ids.add(deck.id)
                result.append(deck)
        if len(result) >= 4:
            break

    return result


def _extract_fallback_decks_non_war(
    battlelog: list[dict[str, Any]],
    exclude_mode: GameMode,
    current_deck: Optional[DeckInfo],
) -> list[DeckInfo]:
    """Fallback priority order for non-CW modes:
    league (pathOfLegend) -> ladder (PvP) -> challenge/tournament -> any recent 1v1 -> profile currentDeck.
    """
    steps: list[tuple[GameMode | None, set[str], tuple[str, ...], str, bool]] = [
        (GameMode.PATH_OF_LEGEND, PATH_OF_LEGEND_TYPES, ("pathoflegend",), "из Лиги", False),
        (GameMode.LADDER, LADDER_BATTLE_TYPES, (), "из Ладдера", False),
        (
            GameMode.CHALLENGE,
            CHALLENGE_TYPES | TOURNAMENT_TYPES,
            ("challenge", "tournament"),
            "из Испытания",
            False,
        ),
        (None, set(), (), "из 1v1", True),
    ]

    for step_mode, allowed_types, subs, badge, any_1v1 in steps:
        if step_mode is not None and step_mode == exclude_mode:
            continue
        found = _extract_mode_decks(
            battlelog,
            allowed_types=allowed_types,
            mode_label=badge,
            substring_matches=subs,
            any_1v1=any_1v1,
            label_is_exact_badge=True,
        )
        if found:
            return found

    if current_deck is not None:
        return [current_deck.model_copy(update={"source_label": "из Профиля"})]
    return []


def parse_decks_for_mode(
    battlelog: list[dict[str, Any]],
    mode: GameMode,
    player_profile: Optional[PlayerProfile] = None,
) -> list[DeckInfo]:
    cur = player_profile.current_deck if player_profile else None

    # Clan War: STRICT 32-unique-cards rule, NEVER pad or fallback from other modes
    if mode == GameMode.WAR:
        return extract_strict_war_decks(battlelog)

    if mode == GameMode.PATH_OF_LEGEND:
        primary = _extract_mode_decks(battlelog, PATH_OF_LEGEND_TYPES, "Путь легенд", ("pathoflegend",))
    elif mode == GameMode.LADDER:
        primary = _extract_mode_decks(battlelog, LADDER_BATTLE_TYPES, "Трофейная дорога")
    elif mode == GameMode.TOURNAMENT:
        primary = _extract_mode_decks(battlelog, TOURNAMENT_TYPES, "Турнир", ("tournament",))
    else:
        primary = _extract_mode_decks(battlelog, CHALLENGE_TYPES, "Испытания", ("challenge",))

    if primary:
        return primary

    return _extract_fallback_decks_non_war(battlelog, exclude_mode=mode, current_deck=cur)
