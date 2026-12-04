"""Battle replays as HTML files, in the format of Pokémon Showdown replays.

    from replay_html import write_replay_html

    write_replay_html(
        "logs/replay.html", turn_logs, team_p1, team_p2,
        p1_name="Alice", p2_name="Bob", winner="Alice",
    )

``turn_logs`` is the battle's list of :class:`TurnLog` (one per resolved
turn, replacement turns included) and the teams are the two lists of
Pokémon the battle started with, lead first. The page embeds the battle in
Showdown's text protocol and loads Showdown's replay viewer script to play
it, so opening it needs an internet connection.

Our engine has no status conditions, critical hits or weather, so those
never appear in the replay. Battles are assumed to start at full HP, with
team slot 0 on the field.
"""

from __future__ import annotations

import html
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Optional, Sequence

from classes.pokemon import Pokemon
from classes.turn_log import (
    FaintEvent,
    MoveEvent,
    MoveResult,
    Player,
    StageChange,
    SwitchEvent,
    TurnLog,
)

# Our stat names -> the protocol's.
_STAT_IDS = {
    "attack": "atk", "defense": "def", "sp_attack": "spa",
    "sp_defense": "spd", "speed": "spe",
    "accuracy": "accuracy", "evasion": "evasion",
}
# Side conditions the engine models, and how long they last (as in the
# turn resolver: set to 5 turns when used while down, counted down at the
# end of each turn that isn't a replacement turn).
_SCREENS = ("Reflect", "Light Screen")
_SCREEN_TURNS = 5
LEVEL = 50

_STYLE = (
    "html,body {font-family:Verdana, sans-serif;font-size:10pt;margin:0;padding:0;}"
    "body{padding:12px 0;}"
    ".battle-log {font-family:Verdana, sans-serif;font-size:10pt;}"
    ".subtle {color:#3A4A66;}"
)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

def _active(player: Player, name: str) -> str:
    """The protocol's name for an active Pokémon, e.g. ``p1a: Tauros``."""
    return f"{player}a: {name}"


def _hp(hp: int, max_hp: int) -> str:
    return "0 fnt" if hp <= 0 else f"{hp}/{max_hp}"


def _switch_line(player: Player, name: str, hp: int, max_hp: int) -> str:
    return f"|switch|{_active(player, name)}|{name}, L{LEVEL}|{_hp(hp, max_hp)}"


def _stage_line(change: StageChange) -> str:
    kind = "-unboost" if change.stages < 0 else "-boost"
    stat = _STAT_IDS.get(change.stat, change.stat)
    return f"|{kind}|{_active(change.player, change.pokemon)}|{stat}|{abs(change.stages)}"


def _move_lines(event: MoveEvent) -> list[str]:
    if event.result is MoveResult.SKIPPED:
        return []  # it fainted first: the replay shows nothing

    defender_player: Player = "p2" if event.player == "p1" else "p1"
    user = _active(event.player, event.attacker)
    target = _active(defender_player, event.defender)
    move = "Struggle" if event.is_struggle else event.move_name

    if event.result is MoveResult.MISS:
        return [f"|move|{user}|{move}|{target}|[miss]", f"|-miss|{user}|{target}"]
    if event.result is MoveResult.FAILED:
        return [f"|move|{user}|{move}|{target}", f"|-fail|{user}"]
    if event.result is MoveResult.IMMUNE:
        return [f"|move|{user}|{move}|{target}", f"|-immune|{target}"]

    # Screens and moves that only changed the user's stats were aimed at the
    # user (e.g. Reflect, Swords Dance), not at the foe.
    if event.damage == 0 and (
        event.move_name in _SCREENS
        or (event.stage_changes and all(c.player == event.player for c in event.stage_changes))
    ):
        target = user
    lines = [f"|move|{user}|{move}|{target}"]
    effectiveness: Optional[Fraction] = event.effectiveness
    if event.damage > 0 and effectiveness is not None:
        if effectiveness > 1:
            lines.append(f"|-supereffective|{target}")
        elif effectiveness < 1:
            lines.append(f"|-resisted|{target}")
    if event.damage > 0:
        lines.append(f"|-damage|{target}|{_hp(event.defender_hp, event.defender_max_hp)}")
    if event.recoil > 0:
        lines.append(
            f"|-damage|{user}|{_hp(event.attacker_hp, event.attacker_max_hp)}|[from] Recoil"
        )
    lines.extend(_stage_line(change) for change in event.stage_changes)
    return lines


def battle_to_protocol(
    turn_logs: Iterable[TurnLog],
    team_p1: Sequence[Pokemon],
    team_p2: Sequence[Pokemon],
    p1_name: str = "p1",
    p2_name: str = "p2",
    winner: Optional[str] = None,
    format_name: str = "GCA Simulation",
    p1_avatar: str = "",
    p2_avatar: str = "",
) -> str:
    """The battle as Showdown protocol lines (the replay's battle log).

    ``winner`` is ``p1_name``, ``p2_name`` or ``"Tie"``; leave it ``None``
    for a battle that didn't finish.

    ``p1_avatar`` / ``p2_avatar`` pick the trainer pictures: the name of a
    Showdown trainer sprite, e.g. ``"red"``, ``"blue"``, ``"cynthia"`` (any
    file name from https://play.pokemonshowdown.com/sprites/trainers/,
    without ``.png``). Empty: the viewer's default.
    """
    names = {"p1": p1_name, "p2": p2_name}
    lines = [
        "|gametype|singles",
        f"|player|p1|{p1_name}|{p1_avatar}|",
        f"|player|p2|{p2_name}|{p2_avatar}|",
        f"|teamsize|p1|{len(team_p1)}",
        f"|teamsize|p2|{len(team_p2)}",
        "|gen|9",
        f"|tier|{format_name}",
        "|",
        "|start",
        _switch_line("p1", team_p1[0].name, team_p1[0].max_hp, team_p1[0].max_hp),
        _switch_line("p2", team_p2[0].name, team_p2[0].max_hp, team_p2[0].max_hp),
    ]

    screens: dict[tuple[Player, str], int] = {}
    turn_number = 0
    for turn_log in turn_logs:
        replacement = turn_log.is_replacement
        if not replacement:
            # Replacement turns aren't turns in the replay: their switches
            # show up between the turn with the faint and the next one.
            turn_number += 1
            lines.append(f"|turn|{turn_number}")
            lines.append("|")

        for event in turn_log.events:
            if isinstance(event, SwitchEvent):
                lines.append(_switch_line(event.player, event.to_pokemon, event.hp, event.max_hp))
            elif isinstance(event, MoveEvent):
                lines.extend(_move_lines(event))
                key = (event.player, event.move_name)
                if (
                    event.result is MoveResult.HIT
                    and event.move_name in _SCREENS
                    and screens.get(key, 0) == 0
                ):
                    screens[key] = _SCREEN_TURNS
                    lines.append(f"|-sidestart|{event.player}: {names[event.player]}|{event.move_name}")
            elif isinstance(event, FaintEvent):
                lines.append(f"|faint|{_active(event.player, event.pokemon)}")

        if not replacement:
            for (player, screen), turns_left in list(screens.items()):
                if turns_left <= 0:
                    continue
                screens[(player, screen)] = turns_left - 1
                if turns_left == 1:
                    lines.append(f"|-sideend|{player}: {names[player]}|{screen}")
            lines.append("|upkeep")

    if winner is not None:
        lines.append("|")
        lines.append("|tie" if winner == "Tie" else f"|win|{winner}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

def replay_html(
    turn_logs: Iterable[TurnLog],
    team_p1: Sequence[Pokemon],
    team_p2: Sequence[Pokemon],
    p1_name: str = "p1",
    p2_name: str = "p2",
    winner: Optional[str] = None,
    format_name: str = "GCA Simulation",
    p1_avatar: str = "",
    p2_avatar: str = "",
) -> str:
    """The replay page: the battle log plus Showdown's replay viewer."""
    log = battle_to_protocol(
        turn_logs, team_p1, team_p2, p1_name, p2_name, winner, format_name,
        p1_avatar, p2_avatar,
    )
    # As in Showdown's replay files: "/" escaped, so the log can't close the
    # <script> it lives in.
    log = log.replace("/", "\\/")
    title = html.escape(f"[{format_name}] replay: {p1_name} vs. {p2_name}")
    header = (
        f"<strong>[{html.escape(format_name)}]</strong><br />"
        f"<span class=\"subtle\">{html.escape(p1_name)}</span> vs. "
        f"<span class=\"subtle\">{html.escape(p2_name)}</span>"
    )
    return f"""<!DOCTYPE html>
<meta charset="utf-8" />
<!-- version 1 -->
<title>{title}</title>
<style>
{_STYLE}
</style>
<div class="wrapper replay-wrapper" style="max-width:1180px;margin:0 auto">
<input type="hidden" name="replayid" value="gca-{uuid.uuid4().hex}" />
<div class="battle"></div><div class="battle-log"></div><div class="replay-controls"></div><div class="replay-controls-2"></div>
<h1 style="font-weight:normal;text-align:center">{header}</h1>
<script type="text/plain" class="battle-log-data">{log}
</script>
</div>
<script>
let daily = Math.floor(Date.now()/1000/60/60/24);document.write('<script src="https://play.pokemonshowdown.com/js/replay-embed.js?version'+daily+'"></'+'script>');
</script>
"""


def write_replay_html(
    path: str | Path,
    turn_logs: Iterable[TurnLog],
    team_p1: Sequence[Pokemon],
    team_p2: Sequence[Pokemon],
    p1_name: str = "p1",
    p2_name: str = "p2",
    winner: Optional[str] = None,
    format_name: str = "GCA Simulation",
    p1_avatar: str = "",
    p2_avatar: str = "",
) -> Path:
    """Write the replay page to ``path`` (folders are created). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        replay_html(
            turn_logs, team_p1, team_p2, p1_name, p2_name, winner, format_name,
            p1_avatar, p2_avatar,
        ),
        encoding="utf-8",
    )
    return path
