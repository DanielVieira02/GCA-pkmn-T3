"""Per-battle statistics, accumulated from turn events.

    stats = BattleStatistics(alice_side, bob_side)
    for turn_log in history:            # one TurnLog per resolved turn
        stats = stats.apply_turn(turn_log)
    stats.finish(winner)

or in one call: ``BattleStatistics.from_turn_logs(alice_side, bob_side, history, winner)``.
Many battles are then averaged per species with ``PokemonAvgStatistics``.

``player_a`` is ``"p1"`` in the turn logs, ``player_b`` is ``"p2"``. Pass the
sides as they were *before* the battle started: their active Pokémon is where
the tracking begins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, TextIO

from classes.field_side import FieldSide
from classes.move import Move
from classes.pokemon import Pokemon
from classes.turn_log import (
    FaintEvent, MoveEvent, MoveResult, Player, SwitchEvent, TurnEvent, TurnLog,
)


# Results that mean the move was actually used (PP spent / Struggle executed).
_USED_RESULTS = (MoveResult.HIT, MoveResult.MISS, MoveResult.IMMUNE)


@dataclass(slots=True)
class MoveBattleStatus:
    """How one move performed during a battle.

    Damage contribution is measured as a percentage of the target's max HP,
    so hits on bulky and frail targets are comparable.
    """

    name: str
    times_used: int = 0
    times_hit: int = 0
    total_percentage_damage_contribution: float = 0.0

    @classmethod
    def from_move(cls, move: Move) -> MoveBattleStatus:
        return cls(name=move.name)

    @property
    def avg_damage_per_use(self) -> float:
        """Average % of the target's max HP dealt per use (misses count as 0)."""
        if self.times_used == 0:
            return 0.0
        return self.total_percentage_damage_contribution / self.times_used

    @property
    def avg_damage_per_hit(self) -> float:
        """Average % of the target's max HP dealt per use that connected."""
        if self.times_hit == 0:
            return 0.0
        return self.total_percentage_damage_contribution / self.times_hit

    @property
    def accuracy(self) -> float:
        """Fraction of uses that connected."""
        return self.times_hit / self.times_used if self.times_used else 0.0

    def add_use(self, hit: bool, damage_percentage: float = 0.0) -> None:
        self.times_used += 1
        if hit:
            self.times_hit += 1
        self.total_percentage_damage_contribution += damage_percentage

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "times_used": self.times_used,
            "times_hit": self.times_hit,
            "total_percentage_damage_contribution":
                self.total_percentage_damage_contribution,
            "avg_damage_per_use": self.avg_damage_per_use,
            "avg_damage_per_hit": self.avg_damage_per_hit,
        }

    def log(self, file: Optional[TextIO] = None) -> None:
        """Print the statistics to ``file`` (default: the console)."""
        message_log=f'''\t\t- {self.name}
\t\t\t Times used: {self.times_used}\tTimes hit:{self.times_hit}
\t\t\t Average damage per use: {self.avg_damage_per_use}
\t\t\t Average damage per hit: {self.avg_damage_per_hit}
\t\t\t Total percentage damage contribution: {self.total_percentage_damage_contribution}'''
        print(message_log, file=file)


@dataclass(slots=True)
class PokemonBattleStatus:
    """How one team member did during a battle.

    turns_as_active      : Turns it was on the field for the move phase
                           (replacement turns don't count).
    turns_until_fainting : Turn number it fainted on, or -1 if it never did.
    times_swapped_out    : Times its trainer chose to switch it out.
    moves                : One entry per known move, plus Struggle if used.
    """

    dex_number: int
    name: str
    turns_as_active: int = 0
    turns_until_fainting: int = -1
    times_swapped_out: int = 0
    damage_dealt: int = 0
    damage_taken: int = 0
    moves: list[MoveBattleStatus] = field(default_factory=list)

    @classmethod
    def from_pokemon(cls, pokemon: Pokemon) -> PokemonBattleStatus:
        return cls(
            dex_number=pokemon.pokedex_number,
            name=pokemon.name,
            moves=[MoveBattleStatus.from_move(m) for m in pokemon.moves],
        )

    @property
    def fainted(self) -> bool:
        return self.turns_until_fainting != -1

    def move(self, name: str) -> MoveBattleStatus:
        """The entry for move ``name``, created on first use (e.g. Struggle)."""
        for move_status in self.moves:
            if move_status.name == name:
                return move_status
        move_status = MoveBattleStatus(name=name)
        self.moves.append(move_status)
        return move_status

    def to_dict(self) -> dict:
        return {
            "dex_number": self.dex_number,
            "name": self.name,
            "turns_as_active": self.turns_as_active,
            "turns_until_fainting": self.turns_until_fainting,
            "times_swapped_out": self.times_swapped_out,
            "damage_dealt": self.damage_dealt,
            "damage_taken": self.damage_taken,
            "moves": [m.to_dict() for m in self.moves],
        }


class BattleStatistics:
    """Statistics for a whole battle, built up one turn event at a time.

    ``apply_event`` and ``apply_turn`` update this instance and return it,
    so calls can be chained or folded over a battle's history.
    """

    def __init__(
        self,
        player_a: FieldSide,
        player_b: FieldSide,
        player_a_name: str = "p1",
        player_b_name: str = "p2",
    ) -> None:
        # The names ``finish(winner)`` is called with, to map it to a team.
        self.player_a_name = player_a_name
        self.player_b_name = player_b_name
        self.turns: int = 0
        self.winner: Optional[str] = None
        # Id of the saved battle log, when the battle was saved (see
        # ``battle_record.py``).
        self.battle_id: Optional[str] = None
        self.player_a_team: list[PokemonBattleStatus] = [
            PokemonBattleStatus.from_pokemon(p) for p in player_a.pokemon
        ]
        self.player_b_team: list[PokemonBattleStatus] = [
            PokemonBattleStatus.from_pokemon(p) for p in player_b.pokemon
        ]
        # Team slot currently on the field, per player.
        self._active: dict[Player, int] = {
            "p1": player_a.active_index,
            "p2": player_b.active_index,
        }

    # ---- construction ----------------------------------------------------

    @classmethod
    def from_turn_logs(
        cls,
        player_a: FieldSide,
        player_b: FieldSide,
        turn_logs: Iterable[TurnLog],
        winner: Optional[str] = None,
        player_a_name: str = "Alice",
        player_b_name: str = "Bob",
    ) -> BattleStatistics:
        """Build the statistics for a finished (or partial) battle."""
        status = cls(player_a, player_b, player_a_name, player_b_name)
        for turn_log in turn_logs:
            status.apply_turn(turn_log)
        if winner is not None:
            status.finish(winner)
        return status

    # ---- updates ---------------------------------------------------------

    def apply_turn(self, turn_log: TurnLog) -> BattleStatistics:
        """Count one turn and apply all of its events. Returns ``self``."""
        self.turns = max(self.turns, turn_log.turn)

        # Whoever is on the field after the chosen switches fights this turn.
        # Replacement turns (after a faint) have no move phase: nobody counts.
        if not turn_log.is_replacement:
            active = dict(self._active)
            for event in turn_log.events:
                if isinstance(event, SwitchEvent):
                    active[event.player] = self._slot_for(event)
            for player, slot in active.items():
                if slot >= 0:
                    self.team(player)[slot].turns_as_active += 1

        for event in turn_log.events:
            self.apply_event(event, turn_log.turn)
        return self

    def apply_event(self, event: TurnEvent, turn: Optional[int] = None) -> BattleStatistics:
        """Apply a single event. ``turn`` (default: the latest turn seen) is
        recorded as the fainting turn for a FaintEvent. Returns ``self``."""
        turn = self.turns if turn is None else turn

        if isinstance(event, SwitchEvent):
            outgoing = self._active[event.player]
            if not event.forced and outgoing >= 0:
                self.team(event.player)[outgoing].times_swapped_out += 1
            self._active[event.player] = self._slot_for(event)

        elif isinstance(event, MoveEvent):
            if event.result not in _USED_RESULTS:
                return self
            attacker = self.active_status(event.player)
            hit = event.result is MoveResult.HIT
            percentage = (
                100 * event.damage / event.defender_max_hp
                if event.defender_max_hp else 0.0
            )
            if attacker is not None:
                attacker.move(event.move_name).add_use(hit, percentage)
                attacker.damage_dealt += event.damage
                attacker.damage_taken += event.recoil
            defender = self.active_status(_other(event.player))
            if defender is not None:
                defender.damage_taken += event.damage

        elif isinstance(event, FaintEvent):
            fainted = self.active_status(event.player)
            if fainted is not None and not fainted.fainted:
                fainted.turns_until_fainting = turn

        return self

    def finish(self, winner: str) -> BattleStatistics:
        """Record the battle's result (``"Tie"`` for a draw). Returns ``self``."""
        self.winner = winner
        return self

    # ---- queries ---------------------------------------------------------

    def team(self, player: Player) -> list[PokemonBattleStatus]:
        return self.player_a_team if player == "p1" else self.player_b_team

    def result_for(self, player: Player) -> Optional[str]:
        """``"win"``, ``"loss"`` or ``"tie"`` for ``player``; ``None`` while the
        battle has no recorded winner."""
        if self.winner is None:
            return None
        if self.winner == "Tie":
            return "tie"
        name = self.player_a_name if player == "p1" else self.player_b_name
        return "win" if self.winner == name else "loss"

    def active_status(self, player: Player) -> Optional[PokemonBattleStatus]:
        slot = self._active[player]
        return self.team(player)[slot] if slot >= 0 else None

    def to_dict(self) -> dict:
        return {
            "battle_id": self.battle_id,
            "turns": self.turns,
            "winner": self.winner,
            "player_a_name": self.player_a_name,
            "player_b_name": self.player_b_name,
            "player_a_team": [p.to_dict() for p in self.player_a_team],
            "player_b_team": [p.to_dict() for p in self.player_b_team],
        }

    # ---- helpers ---------------------------------------------------------

    def _slot_for(self, event: SwitchEvent) -> int:
        """Team slot of the Pokémon a switch brings in."""
        if event.to_index is not None:
            return event.to_index
        # Older events without a slot: fall back to the first matching name
        # that hasn't fainted.
        team = self.team(event.player)
        for slot, member in enumerate(team):
            if member.name == event.to_pokemon and not member.fainted:
                return slot
        raise ValueError(f"{event.to_pokemon!r} is not on {event.player}'s team")


def _other(player: Player) -> Player:
    return "p2" if player == "p1" else "p1"


@dataclass(slots=True)
class PokemonAverages:
    """One species' totals across many battles, with averages as properties.

    Every team member counts as one appearance, so a species used twice in
    one team contributes two. Averages are per appearance unless noted.
    """

    name: str
    dex_number: int
    appearances: int = 0
    wins: int = 0
    losses: int = 0
    ties: int = 0
    faints: int = 0
    total_turns_as_active: int = 0
    total_turns_until_fainting: int = 0  # summed over appearances that fainted
    total_times_swapped_out: int = 0
    total_damage_dealt: int = 0
    total_damage_taken: int = 0
    moves: dict[str, MoveBattleStatus] = field(default_factory=dict)

    def add(self, status: PokemonBattleStatus, result: Optional[str]) -> None:
        """Add one appearance; ``result`` is ``"win"``, ``"loss"``, ``"tie"``
        or ``None`` (battle without a recorded winner)."""
        self.appearances += 1
        if result == "win":
            self.wins += 1
        elif result == "loss":
            self.losses += 1
        elif result == "tie":
            self.ties += 1
        if status.fainted:
            self.faints += 1
            self.total_turns_until_fainting += status.turns_until_fainting
        self.total_turns_as_active += status.turns_as_active
        self.total_times_swapped_out += status.times_swapped_out
        self.total_damage_dealt += status.damage_dealt
        self.total_damage_taken += status.damage_taken
        for move in status.moves:
            total = self.moves.setdefault(move.name, MoveBattleStatus(name=move.name))
            total.times_used += move.times_used
            total.times_hit += move.times_hit
            total.total_percentage_damage_contribution += (
                move.total_percentage_damage_contribution
            )

    # ---- averages --------------------------------------------------------

    @staticmethod
    def _ratio(total: float, count: int) -> float:
        return total / count if count else 0.0

    @property
    def decided(self) -> int:
        """Appearances in battles that had a recorded result."""
        return self.wins + self.losses + self.ties

    @property
    def win_rate(self) -> float:
        """Share of decided battles its team won (ties count as not won)."""
        return self._ratio(self.wins, self.decided)

    @property
    def faint_rate(self) -> float:
        return self._ratio(self.faints, self.appearances)

    @property
    def avg_turns_as_active(self) -> float:
        return self._ratio(self.total_turns_as_active, self.appearances)

    @property
    def avg_turns_until_fainting(self) -> float:
        """Average fainting turn, over the appearances where it fainted."""
        return self._ratio(self.total_turns_until_fainting, self.faints)

    @property
    def avg_times_swapped_out(self) -> float:
        return self._ratio(self.total_times_swapped_out, self.appearances)

    @property
    def avg_damage_dealt(self) -> float:
        return self._ratio(self.total_damage_dealt, self.appearances)

    @property
    def avg_damage_taken(self) -> float:
        return self._ratio(self.total_damage_taken, self.appearances)

    @property
    def damage_dealt_per_active_turn(self) -> float:
        return self._ratio(self.total_damage_dealt, self.total_turns_as_active)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "dex_number": self.dex_number,
            "appearances": self.appearances,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "win_rate": self.win_rate,
            "faint_rate": self.faint_rate,
            "avg_turns_as_active": self.avg_turns_as_active,
            "avg_turns_until_fainting": self.avg_turns_until_fainting,
            "avg_times_swapped_out": self.avg_times_swapped_out,
            "avg_damage_dealt": self.avg_damage_dealt,
            "avg_damage_taken": self.avg_damage_taken,
            "damage_dealt_per_active_turn": self.damage_dealt_per_active_turn,
            "moves": [m.to_dict() for m in self.moves.values()],
        }

    def log(self, file: Optional[TextIO] = None) -> None:
        """Print the statistics to ``file`` (default: the console)."""
        message_log = f'''|{'-' * 140}|
\tPokémon: {self.name}
\tAppearances: {self.appearances}
\tWins: {self.wins} Losses: {self.losses} {f"Ties: {self.ties}" if self.ties > 0 else ""}
\tWin rate: {self.win_rate} Faint rate: {self.faint_rate}
\tAverage...
\t\tturns as active: {self.avg_turns_as_active}\tturns until fainting: {self.avg_turns_until_fainting}
\t\tdamage dealt: {self.avg_damage_dealt}\tdamage taken: {self.avg_damage_taken}
\t\ttimes swapped out: {self.avg_times_swapped_out}
\tMoves:'''
        print(message_log, file=file)
        for m in self.moves.values():
            m.log(file)

class PokemonAvgStatistics:
    """Per-species averages over a list of battles.

        avg = PokemonAvgStatistics(battle_statistics_list)
        avg["Venusaur"].win_rate
        for species in avg.sorted_by("win_rate"):
            ...

    Species are keyed by name (forms such as "Raichu-Alola" stay separate).
    More battles can be folded in later with ``add_battle``.

    ``player`` restricts the data to one player's team:

    * ``None`` (default): both teams of every battle.
    * ``"p1"`` / ``"p2"``: that side of every battle.
    * a player name, e.g. ``"Alice"``: whichever side that name played in
      each battle (matched against ``player_a_name`` / ``player_b_name``).
      Battles the player wasn't in are skipped and not counted.
    """

    def __init__(
        self,
        battles: Iterable[BattleStatistics] = (),
        player: Optional[str] = None,
    ) -> None:
        self.player = player
        self.battles: int = 0
        self.total_turns: int = 0
        self.pokemon: dict[str, PokemonAverages] = {}
        self.wins: int = 0
        for battle in battles:
            self.add_battle(battle)

    def _sides(self, battle: BattleStatistics) -> list[Player]:
        """The sides of ``battle`` that this instance collects."""
        if self.player is None:
            return ["p1", "p2"]
        if self.player in ("p1", "p2"):
            return [self.player]
        return [
            side for side, name in (("p1", battle.player_a_name),
                                    ("p2", battle.player_b_name))
            if name == self.player
        ]

    def add_battle(self, battle: BattleStatistics) -> PokemonAvgStatistics:
        """Fold one battle's statistics in (only the selected player's team).
        A battle the selected player wasn't in is ignored. Returns ``self``."""
        sides = self._sides(battle)
        if not sides:
            return self
        self.battles += 1
        self.total_turns += battle.turns
        for player in sides:
            team = battle.team(player)
            result = battle.result_for(player)
            if result == "win":
                self.wins += 1
            for status in team:
                averages = self.pokemon.get(status.name)
                if averages is None:
                    averages = PokemonAverages(status.name, status.dex_number)
                    self.pokemon[status.name] = averages
                averages.add(status, result)
        return self

    # ---- queries ---------------------------------------------------------

    @property
    def avg_battle_length(self) -> float:
        return self.total_turns / self.battles if self.battles else 0.0

    @property
    def win_rate(self) -> float:
        """Wins per battle (ties count as not won)."""
        return self.wins / self.battles if self.battles else 0.0

    # ---- ordering: by wins -----------------------------------------------
    # ``sorted(stats)`` goes from fewest to most wins; pass ``reverse=True``
    # for the best first. Only ``<`` and ``>`` are defined, so ``==`` still
    # means "same object" and instances stay hashable.

    def __lt__(self, other: PokemonAvgStatistics) -> bool:
        if not isinstance(other, PokemonAvgStatistics):
            return NotImplemented
        return self.wins < other.wins

    def __gt__(self, other: PokemonAvgStatistics) -> bool:
        if not isinstance(other, PokemonAvgStatistics):
            return NotImplemented
        return self.wins > other.wins

    def __getitem__(self, name: str) -> PokemonAverages:
        return self.pokemon[name]

    def __contains__(self, name: object) -> bool:
        return name in self.pokemon

    def __iter__(self):
        return iter(self.pokemon.values())

    def __len__(self) -> int:
        return len(self.pokemon)

    def sorted_by(
        self,
        attribute: str,
        descending: bool = True,
        min_appearances: int = 1,
    ) -> list[PokemonAverages]:
        """Species ordered by any PokemonAverages attribute or property,
        e.g. ``"win_rate"`` or ``"avg_damage_dealt"``, ignoring those seen
        fewer than ``min_appearances`` times."""
        eligible = [p for p in self.pokemon.values() if p.appearances >= min_appearances]
        return sorted(eligible, key=lambda p: getattr(p, attribute), reverse=descending)

    def to_dict(self) -> dict:
        return {
            "player": self.player,
            "battles": self.battles,
            "wins": self.wins,
            "win_rate": self.win_rate,
            "avg_battle_length": self.avg_battle_length,
            "pokemon": {name: p.to_dict() for name, p in self.pokemon.items()},
        }

    def log(self, file: Optional[TextIO] = None) -> None:
        """Print the statistics to ``file`` (default: the console)."""
        message_log = f'''
Player: {self.player}
Battles: {self.battles}\tWins:{self.wins}
Avg Batle Length: {self.avg_battle_length}'''
        print(message_log, file=file)
        for p in self.pokemon.values():
            p.log(file)