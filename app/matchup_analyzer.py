from __future__ import annotations

from typing import Optional

from .models import (
    CardInfo,
    DeckDuelStatus,
    DeckInfo,
    DuelRecommendation,
    MatchupAnalysis,
    MyDeckWinChance,
)

TANK_KILLERS = {
    "p.e.k.k.a", "mini p.e.k.k.a", "inferno dragon", "inferno tower",
    "hunter", "lumberjack", "prince", "fisherman", "mighty miner",
    "elite barbarians", "barbarians", "sparky", "cannon cart",
    "skeleton army", "goblin gang", "guards", "monk", "zappies",
}

HEAVY_GROUND_THREATS = {
    "golem", "electro giant", "giant", "goblin giant", "royal giant",
    "mega knight", "hog rider", "ram rider", "battle ram",
    "royal hogs", "elixir golem", "rune giant", "p.e.k.k.a", "boss bandit",
}

RIDER_WIN_CONS = {
    "hog rider", "ram rider", "battle ram", "royal hogs", "royal giant",
}

AIR_HEAVY_THREATS = {"balloon", "lava hound"}

AIR_SUPPORT_THREATS = {
    "balloon", "lava hound", "skeleton barrel", "flying machine",
    "baby dragon", "inferno dragon", "electro dragon", "phoenix",
    "minion horde", "bats", "minions",
}

STRONG_ANTI_AIR = {
    "musketeer", "archer queen", "electro wizard", "hunter", "wizard",
    "executioner", "magic archer", "little prince", "tesla",
    "inferno tower", "mega minion", "phoenix", "flying machine",
    "ice wizard", "princess", "dart goblin", "firecracker", "archers",
    "mother witch", "minion horde", "minions", "bats", "tornado",
    "rocket", "ram rider",
}

SMALL_SPELLS = {
    "the log", "barbarian barrel", "zap", "giant snowball",
    "arrows", "royal delivery", "tornado", "rage", "void",
}

BAIT_SPAM_THREATS = {
    "goblin barrel", "wall breakers", "skeleton barrel", "goblin drill",
    "graveyard", "princess", "dart goblin", "goblin gang",
    "skeleton army", "minion horde", "suspicious bush",
}

DEFENSIVE_BUILDINGS = {
    "cannon", "tesla", "bomb tower", "inferno tower", "tombstone",
    "goblin cage", "mortar", "x-bow", "furnace", "goblin hut", "barbarian hut",
}

HEAVY_SPELLS = {
    "fireball", "poison", "lightning", "rocket", "earthquake", "freeze",
}


def _fmt(names: list[str]) -> str:
    return ", ".join(" ".join(p.capitalize() for p in w.split(" ")) for w in names[:2])


def _cheapest_four_cycle(cards: list[CardInfo]) -> int:
    return sum(sorted(c.elixir_cost for c in cards)[:4])


def compute_my_deck_win_chances(
    my_decks: list[DeckInfo],
    my_statuses: dict[int, DeckDuelStatus],
    enemy_deck: DeckInfo,
) -> list[MyDeckWinChance]:
    res: list[MyDeckWinChance] = []
    for idx, deck in enumerate(my_decks):
        if my_statuses.get(idx) == DeckDuelStatus.USED:
            continue
        res.append(MyDeckWinChance(deck_index=idx, win_chance_percent=analyze_matchup(deck, enemy_deck).win_chance_percent))
    return res


def analyze_matchup(my_deck: DeckInfo, enemy_deck: DeckInfo) -> MatchupAnalysis:
    my_names = {c.name.lower() for c in my_deck.cards}
    enemy_names = {c.name.lower() for c in enemy_deck.cards}
    score_delta = 0.0

    # 1. Ground tank & rider defense
    my_tank_killers = sum(1 for n in my_names if n in TANK_KILLERS)
    enemy_tank_killers = sum(1 for n in enemy_names if n in TANK_KILLERS)
    enemy_ground = [n for n in enemy_names if n in HEAVY_GROUND_THREATS]
    my_ground = [n for n in my_names if n in HEAVY_GROUND_THREATS]

    if enemy_ground and my_tank_killers >= 2:
        score_delta += 6.0
        tank_hint = f"Танки/всадники: отличная защита ({len(enemy_ground)} угроз vs {my_tank_killers} анти-танк карт)"
    elif enemy_ground and my_tank_killers == 1:
        score_delta += 1.0
        tank_hint = f"Танки/всадники: берегите единственного киллера под {_fmt(enemy_ground)}"
    elif enemy_ground and my_tank_killers == 0:
        score_delta -= 9.5
        tank_hint = f"Танки/всадники: уязвимость! Нет прямого ДПС против {_fmt(enemy_ground)}"
    elif my_ground and enemy_tank_killers == 0:
        score_delta += 6.0
        tank_hint = "Танки/всадники: у врага слабая защита против вашего давления"
    else:
        tank_hint = "Танки/всадники: сбалансированный размен по земле"

    # 2. Air defense
    my_anti_air = sum(1 for n in my_names if n in STRONG_ANTI_AIR)
    enemy_anti_air = sum(1 for n in enemy_names if n in STRONG_ANTI_AIR)
    enemy_heavy_air = [n for n in enemy_names if n in AIR_HEAVY_THREATS]
    enemy_any_air = [n for n in enemy_names if n in AIR_SUPPORT_THREATS]
    my_heavy_air = [n for n in my_names if n in AIR_HEAVY_THREATS]

    if enemy_heavy_air and my_anti_air >= 3:
        score_delta += 6.5
        air_hint = f"ПВО: уверенный контроль воздуха ({my_anti_air} ПВО против {_fmt(enemy_heavy_air)})"
    elif enemy_heavy_air and my_anti_air == 2:
        score_delta += 0.5
        air_hint = f"ПВО: не отдавайте обе ПВО-карты разом против {_fmt(enemy_heavy_air)}"
    elif enemy_heavy_air and my_anti_air <= 1:
        score_delta -= 12.0
        air_hint = f"ПВО: критический дефицит ({my_anti_air} ПВО)! {_fmt(enemy_heavy_air)} крайне опасен"
    elif enemy_any_air and my_anti_air <= 1:
        score_delta -= 5.0
        air_hint = f"ПВО: мало воздуха ({my_anti_air}), экономьте ответы под {_fmt(enemy_any_air)}"
    elif my_heavy_air and enemy_anti_air <= 1:
        score_delta += 9.0
        air_hint = f"ПВО: у врага почти нет ПВО ({enemy_anti_air}), можно давить воздухом"
    else:
        air_hint = f"ПВО: надёжное прикрытие воздуха ({my_anti_air} карт ПВО)"

    # 3. Anti-spam
    my_small = [n for n in my_names if n in SMALL_SPELLS]
    enemy_small = [n for n in enemy_names if n in SMALL_SPELLS]
    enemy_bait = [n for n in enemy_names if n in BAIT_SPAM_THREATS]
    my_bait = [n for n in my_names if n in BAIT_SPAM_THREATS]

    if len(enemy_bait) >= 2 and len(my_small) >= 2:
        score_delta += 6.5
        spam_hint = f"Анти-спам: двойной спелл ({_fmt(my_small)}) легко закрывает спам/бейт"
    elif enemy_bait and len(my_small) == 1:
        score_delta -= 1.0
        spam_hint = f"Анти-спам: держите {_fmt(my_small)} строго под {_fmt(enemy_bait)}"
    elif enemy_bait and not my_small:
        score_delta -= 9.5
        spam_hint = f"Анти-спам: нет мелких спеллов против {_fmt(enemy_bait)} — высокий риск урона"
    elif len(my_bait) >= 2 and not enemy_small:
        score_delta += 8.0
        spam_hint = "Анти-спам: у врага нет мелких спеллов — спам/бейт пройдёт"
    else:
        spam_hint = f"Анти-спам: мелкие спеллы в норме ({len(my_small)} у вас vs {len(enemy_small)} у врага)"

    # 4. Defensive buildings
    my_buildings = [n for n in my_names if n in DEFENSIVE_BUILDINGS]
    enemy_buildings = [n for n in enemy_names if n in DEFENSIVE_BUILDINGS]
    enemy_riders = [n for n in enemy_names if n in RIDER_WIN_CONS]
    my_riders = [n for n in my_names if n in RIDER_WIN_CONS]

    if my_buildings and enemy_riders:
        score_delta += 5.5
        bldg_hint = f"Здания: {_fmt(my_buildings)} стабильно стягивает {_fmt(enemy_riders)}"
    elif not my_buildings and enemy_riders:
        score_delta -= 4.5
        bldg_hint = f"Здания: нет строения против {_fmt(enemy_riders)} — нужна точная расстановка юнитов"
    elif enemy_buildings and my_riders and "earthquake" not in my_names:
        score_delta -= 3.5
        bldg_hint = f"Здания: {_fmt(enemy_buildings)} врага мешает атаке — выманивайте перед пушем"
    elif my_buildings:
        score_delta += 1.5
        bldg_hint = f"Здания: {_fmt(my_buildings)} страхует центр арены"
    else:
        bldg_hint = "Здания: без защитных строений с вашей стороны"

    # 5. Elixir cycle
    diff = my_deck.avg_elixir - enemy_deck.avg_elixir
    my_4 = _cheapest_four_cycle(my_deck.cards)
    enemy_4 = _cheapest_four_cycle(enemy_deck.cards)
    my_heavy = sum(1 for n in my_names if n in HEAVY_SPELLS)
    enemy_heavy = sum(1 for n in enemy_names if n in HEAVY_SPELLS)

    if diff <= -0.5:
        score_delta += 3.5
        cycle_hint = f"Цикл: вы быстрее ({my_deck.avg_elixir} vs {enemy_deck.avg_elixir}, круг {my_4} эл.) — навязывайте темп в 1x"
    elif diff >= 0.5:
        score_delta -= 2.0
        cycle_hint = f"Цикл: вы тяжелее ({my_deck.avg_elixir} vs {enemy_deck.avg_elixir}) — терпите до 2x эликсира и копите волну"
    else:
        spell_note = ", есть преимущество в тяжёлом спелле" if my_heavy > enemy_heavy else ""
        cycle_hint = f"Цикл: равный темп ({my_deck.avg_elixir} vs {enemy_deck.avg_elixir}, круг {my_4} vs {enemy_4} эл.){spell_note}"

    if my_heavy > 0 and enemy_heavy == 0:
        score_delta += 2.0
    elif my_heavy == 0 and enemy_heavy > 0:
        score_delta -= 2.0

    win_chance = max(18, min(82, round(50.0 + score_delta)))
    if win_chance >= 62:
        verdict = "Выгодный матчап"
    elif win_chance >= 54:
        verdict = "Небольшое преимущество"
    elif win_chance >= 47:
        verdict = "Ровный матч (решит скилл)"
    elif win_chance >= 39:
        verdict = "Сложный матчап"
    else:
        verdict = "Тяжёлый контр-матчап"

    return MatchupAnalysis(
        win_chance_percent=win_chance,
        verdict=verdict,
        tank_defense_hint=tank_hint,
        air_defense_hint=air_hint,
        anti_spam_hint=spam_hint,
        building_hint=bldg_hint,
        elixir_cycle_hint=cycle_hint,
    )


def recommend_best_next_duel_deck(
    my_decks: list[DeckInfo],
    my_statuses: dict[int, DeckDuelStatus],
    enemy_decks: list[DeckInfo],
    enemy_statuses: dict[int, DeckDuelStatus],
) -> Optional[DuelRecommendation]:
    if not my_decks or not enemy_decks:
        return None

    my_avail = [i for i in range(len(my_decks)) if my_statuses.get(i, DeckDuelStatus.AVAILABLE) != DeckDuelStatus.USED]
    if not my_avail:
        return None

    enemy_rem = [i for i in range(len(enemy_decks)) if enemy_statuses.get(i, DeckDuelStatus.AVAILABLE) != DeckDuelStatus.USED]
    target_enemy = enemy_rem or list(range(len(enemy_decks)))
    active_enemy = next((i for i in range(len(enemy_decks)) if enemy_statuses.get(i) == DeckDuelStatus.ACTIVE), None)

    candidates: list[DuelRecommendation] = []
    for my_idx in my_avail:
        my_deck = my_decks[my_idx]
        per_enemy = [(e_idx, analyze_matchup(my_deck, enemy_decks[e_idx])) for e_idx in target_enemy]
        wins = [m.win_chance_percent for _, m in per_enemy]
        avg_win = sum(wins) / len(wins)
        worst_win = min(wins)
        safety = worst_win * 0.55 + avg_win * 0.45
        if active_enemy is not None:
            active_win = next((m.win_chance_percent for e_idx, m in per_enemy if e_idx == active_enemy), None)
            if active_win is not None:
                safety = safety * 0.70 + active_win * 0.30

        candidates.append(
            DuelRecommendation(
                recommended_my_deck_index=my_idx,
                avg_win_chance=round(avg_win, 1),
                worst_win_chance=worst_win,
                safety_score=round(safety, 1),
            )
        )

    return max(candidates, key=lambda c: (c.safety_score, c.worst_win_chance, c.avg_win_chance))
