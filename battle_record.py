"""Saved battles: one JSON file per battle, named after the battle's id.

A :class:`BattleRecord` keeps what a replay needs: both teams as they
started (species and moves), the players' names, the winner, and every
turn's :class:`TurnLog`.

    record = BattleRecord(new_battle_id(), team_p1, team_p2, turn_logs, winner="p1")
    path = record.save("logs/run_.../battles")        # .../battles/<id>.json

    record = BattleRecord.load(find_battle_record(battle_id, "logs"))
    record.write_replay("replay.html")
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from classes.pokemon import Pokemon
from classes.turn_log import TurnLog
from replay_html import write_replay_html
from utils import get_database

FORMAT_VERSION = 1


def new_battle_id() -> str:
    """A short random id, unique in practice (12 hex digits)."""
    return uuid.uuid4().hex[:12]


def _team_to_dicts(team: Sequence[Pokemon]) -> list[dict]:
    return [{"name": p.name, "moves": [m.name for m in p.moves]} for p in team]


@dataclass(slots=True)
class BattleRecord:
    """One battle, as saved to and loaded from ``<battle_id>.json``.

    ``team_p1`` / ``team_p2`` hold one ``{"name", "moves"}`` dict per
    Pokémon, lead first; build Pokémon from them with ``build_teams``.
    """

    battle_id: str
    team_p1: list[dict]
    team_p2: list[dict]
    turns: list[TurnLog] = field(default_factory=list)
    winner: Optional[str] = None
    p1_name: str = "p1"
    p2_name: str = "p2"

    @classmethod
    def from_teams(
        cls,
        battle_id: str,
        team_p1: Sequence[Pokemon],
        team_p2: Sequence[Pokemon],
        **kwargs,
    ) -> BattleRecord:
        """A record for a battle between these teams (as they start it)."""
        return cls(battle_id, _team_to_dicts(team_p1), _team_to_dicts(team_p2), **kwargs)

    # ---- files -----------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "battle_id": self.battle_id,
            "p1_name": self.p1_name,
            "p2_name": self.p2_name,
            "winner": self.winner,
            "team_p1": self.team_p1,
            "team_p2": self.team_p2,
            "turns": [t.to_dict() for t in self.turns],
        }

    @classmethod
    def from_dict(cls, data: dict) -> BattleRecord:
        return cls(
            battle_id=data["battle_id"],
            team_p1=data["team_p1"],
            team_p2=data["team_p2"],
            turns=[TurnLog.from_dict(t) for t in data["turns"]],
            winner=data.get("winner"),
            p1_name=data.get("p1_name", "p1"),
            p2_name=data.get("p2_name", "p2"),
        )

    def save(self, directory: str | Path) -> Path:
        """Write ``<directory>/<battle_id>.json`` (folders are created)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.battle_id}.json"
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> BattleRecord:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- replay ----------------------------------------------------------

    def build_teams(self) -> tuple[list[Pokemon], list[Pokemon]]:
        """Fresh Pokémon for both teams, with the saved species and moves."""
        database = get_database()
        by_name = {s.name: s for s in database.species.values()}

        def build(team: list[dict]) -> list[Pokemon]:
            return [database.build(by_name[p["name"]], move_names=p["moves"]) for p in team]

        return build(self.team_p1), build(self.team_p2)

    def write_replay(
        self,
        path: str | Path,
        p1_avatar: str = "ash",
        p2_avatar: str = "blue",
    ) -> Path:
        """Write the battle's HTML replay (see ``replay_html.py``).

        The avatars are Showdown trainer sprite names (see
        ``replay_html.battle_to_protocol``).
        """
        team_p1, team_p2 = self.build_teams()

        # The replay names the players Ash and Blue: the winner must use the
        # same names, or the viewer announces a player that isn't there.
        display_names = {self.p1_name: "Ash", self.p2_name: "Blue"}
        winner = display_names.get(self.winner, self.winner)  # "Tie" / None as they are

        return write_replay_html(
            path, self.turns, team_p1, team_p2,
            p1_name="Ash", p2_name="Blue", winner=winner,
            p1_avatar=p1_avatar, p2_avatar=p2_avatar,
        )


def find_battle_record(battle_id: str, logs_dir: str | Path) -> Path:
    """The saved file of ``battle_id``, searched for anywhere under
    ``logs_dir``. Raises ``FileNotFoundError`` if there is none."""
    matches = sorted(Path(logs_dir).rglob(f"{battle_id}.json"))
    if not matches:
        raise FileNotFoundError(f"no saved battle with id {battle_id!r} under {logs_dir}")
    if len(matches) > 1:
        listed = ", ".join(str(m) for m in matches)
        raise FileExistsError(f"several battles saved with id {battle_id!r}: {listed}")
    return matches[0]
