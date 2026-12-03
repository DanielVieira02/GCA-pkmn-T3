"""Data helpers: load the Pokédex, learnset and move JSON files and build
``Pokemon`` instances from them.

    create_pokemon(3, ["Leaf Storm", "Sludge Bomb"])   # a given species and moves
    create_random_pokemon(random.Random(7))             # a random compatible species
    load_all_pokemon()                                   # every Pokédex entry
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from classes.move import Move, MoveCategory, StatChange
from classes.pokemon import Pokemon, StatBlock
from enums.types import PokemonType


_MOVE_STAT_NAMES = {
    "atk": "attack",
    "def": "defense",
    "spa": "sp_attack",
    "spd": "sp_defense",
    "spe": "speed",
    "accuracy": "accuracy",
    "evasion": "evasion",
}


def _move_stat_changes(move_data: dict) -> tuple[StatChange, ...]:
    changes = []

    def add_boosts(boosts: dict, target: str, chance: int = 100) -> None:
        for stat, stages in boosts.items():
            stat_name = _MOVE_STAT_NAMES.get(stat)
            if stat_name is not None:
                changes.append(StatChange(stat_name, stages, target, chance))

    target = "user" if move_data.get("target") == "self" else "target"
    add_boosts(move_data.get("boosts", {}), target)
    add_boosts(move_data.get("self", {}).get("boosts", {}), "user")

    secondary = move_data.get("secondary", {})
    chance = secondary.get("chance", 100)
    add_boosts(secondary.get("boosts", {}), "target", chance)
    add_boosts(secondary.get("self", {}).get("boosts", {}), "user", chance)
    return tuple(changes)


def _move_from_data(move_data: dict) -> Optional[Move]:
    category = MoveCategory(move_data["category"])
    power = move_data["basePower"]
    if category is MoveCategory.STATUS:
        power = None
    elif not 1 <= power <= 250:
        # The battle engine models fixed base power, not variable-power moves.
        return None

    accuracy = move_data["accuracy"]
    if accuracy is True:
        accuracy = None

    return Move(
        name=move_data["name"],
        type=PokemonType(move_data["type"]),
        category=category,
        power=power,
        accuracy=accuracy,
        pp=move_data["pp"],
        priority=move_data["priority"],
        stat_changes=_move_stat_changes(move_data),
    )


def _normalize_move_name(name: str) -> str:
    return "".join(character for character in name.casefold() if character.isalnum())


_DATA_DIR = Path(__file__).resolve().parent


_MOVE_FIELDS = Move.__slots__


def _copy_move(move: Move) -> Move:
    """Shallow copy of a (frozen, slotted) Move, ~10x faster than copy.copy.

    Skips __post_init__: the source move was already validated.
    """
    new = object.__new__(Move)
    for name in _MOVE_FIELDS:
        object.__setattr__(new, name, getattr(move, name))
    return new


@dataclass(frozen=True, slots=True)
class SpeciesData:
    """One species, preprocessed from pokedex.json + learnsets.json.

    ``learnset`` holds every learnable move id, in learnset order;
    ``usable_moves`` only the ones the battle engine can represent.
    """

    species_id: str
    name: str
    pokedex_number: int
    types: tuple[PokemonType, ...]
    base_stats: StatBlock
    learnset: frozenset[str]
    usable_moves: tuple[Move, ...]


class PokemonDatabase:
    """Pokédex, learnsets and moves, loaded and preprocessed once.

    Reading the JSON files, converting moves and indexing by name/number all
    happen in the constructor; creating a Pokémon afterwards only picks moves
    and builds the object. Use :func:`get_database` for the shared instance
    instead of constructing one per call.
    """

    def __init__(self, data_dir: Path = _DATA_DIR) -> None:
        def load(file_name: str) -> dict:
            with (data_dir / file_name).open(encoding="utf-8") as data_file:
                return json.load(data_file)

        pokedex = load("pokedex.json")
        learnsets = load("learnsets.json")
        moves_data = load("moves.json")

        self.pokedex: dict[str, dict] = pokedex

        # Every move converted once; None = not representable by the engine.
        self._moves: dict[str, Optional[Move]] = {
            move_id: _move_from_data(data) for move_id, data in moves_data.items()
        }
        self._move_ids_by_name: dict[str, str] = {
            _normalize_move_name(name): move_id
            for move_id, data in moves_data.items()
            for name in (move_id, data["name"])
        }

        learnset_by_species = {e["name"]: e["learnset"] for e in learnsets["pokemon"]}
        move_ids = learnsets["moves"]

        # Only species present in both files, in Pokédex order.
        self.species: dict[str, SpeciesData] = {}
        for species_id, entry in pokedex.items():
            indices = learnset_by_species.get(species_id)
            if indices is None:
                continue
            learnset = [move_ids[i] for i in indices]
            stats = entry["baseStats"]
            self.species[species_id] = SpeciesData(
                species_id=species_id,
                name=entry["name"],
                pokedex_number=entry["num"],
                types=tuple(PokemonType(t) for t in entry["types"]),
                base_stats=StatBlock(
                    hp=stats["hp"], attack=stats["atk"], defense=stats["def"],
                    sp_attack=stats["spa"], sp_defense=stats["spd"],
                    speed=stats["spe"],
                ),
                learnset=frozenset(learnset),
                usable_moves=tuple(
                    m for m in (self._moves.get(mid) for mid in learnset)
                    if m is not None
                ),
            )
        self.species_ids: tuple[str, ...] = tuple(self.species)

        # Pokédex number -> every species id with it (forms included), for
        # lookups and error messages.
        self._ids_by_number: dict[int, list[str]] = {}
        for species_id, entry in pokedex.items():
            self._ids_by_number.setdefault(entry["num"], []).append(species_id)

    # ---- lookups ---------------------------------------------------------

    def species_for_number(self, pokedex_number: int) -> SpeciesData:
        """The first species with this Pokédex number that has a learnset."""
        ids = self._ids_by_number.get(pokedex_number)
        if not ids:
            raise ValueError(f"No Pokémon has Pokédex number {pokedex_number}")
        for species_id in ids:
            if species_id in self.species:
                return self.species[species_id]
        names = ", ".join(self.pokedex[i]["name"] for i in ids)
        raise ValueError(
            f"No learnset is available for Pokédex number {pokedex_number} ({names})"
        )

    # ---- building --------------------------------------------------------

    def build(
        self,
        species: SpeciesData,
        move_names: Optional[list[str]] = None,
        rng: Optional[random.Random] = None,
    ) -> Pokemon:
        """A fresh Pokémon of ``species`` with the given or random moves."""
        if move_names is None:
            usable = species.usable_moves
            moves = (rng or random).sample(usable, k=min(4, len(usable)))
        else:
            moves = []
            selected: set[str] = set()
            for move_name in move_names:
                move_id = self._move_ids_by_name.get(_normalize_move_name(move_name))
                if move_id is None:
                    raise ValueError(f"Unknown move name: {move_name!r}")
                if move_id not in species.learnset:
                    raise ValueError(
                        f"{move_name!r} is not in {species.name}'s learnset"
                    )
                if move_id in selected:
                    raise ValueError(f"Duplicate move: {move_name!r}")
                move = self._moves[move_id]
                if move is None:
                    raise ValueError(
                        f"{move_name!r} cannot be represented by the battle engine"
                    )
                selected.add(move_id)
                moves.append(move)

        return Pokemon(
            name=species.name,
            pokedex_number=species.pokedex_number,
            types=species.types,
            base_stats=species.base_stats,
            # Copies, so changing one Pokémon's moves (e.g. PP) never leaks
            # into the cached ones or into other Pokémon.
            moves=[_copy_move(m) for m in moves],
        )


@lru_cache(maxsize=None)
def get_database() -> PokemonDatabase:
    """The shared :class:`PokemonDatabase`, built on first use (once per process)."""
    return PokemonDatabase()


def load_all_pokemon() -> dict[str, dict]:
    """Every species in ``pokedex.json``, keyed by species id (e.g. ``"venusaur"``).

    Each value is the raw Pokédex entry: ``num``, ``name``, ``types`` and
    ``baseStats``. Includes forms with no learnset (see
    :func:`compatible_species_ids`). Returns a new dict; the entries
    themselves are shared, so don't modify them.
    """
    return dict(get_database().pokedex)


def compatible_species_ids() -> list[str]:
    """Species ids that are in both ``pokedex.json`` and ``learnsets.json``,
    in Pokédex order. Only these can be turned into a :class:`Pokemon`."""
    return list(get_database().species_ids)


def create_pokemon(
    pokedex_number: int,
    move_names: Optional[list[str]] = None,
) -> Pokemon:
    """Create a Pokémon with random learnset moves or the specified move names.

    The data files are only read the first time; see :func:`get_database`.
    """
    if isinstance(pokedex_number, bool) or not isinstance(pokedex_number, int):
        raise TypeError("pokedex_number must be an integer")
    if move_names is not None:
        if not isinstance(move_names, list) or any(
            not isinstance(name, str) for name in move_names
        ):
            raise TypeError("move_names must be a list of strings")
        if len(move_names) > 4:
            raise ValueError("A Pokémon can have at most 4 moves")

    database = get_database()
    return database.build(database.species_for_number(pokedex_number), move_names)


def create_random_pokemon(rng: Optional[random.Random] = None) -> Pokemon:
    """Create a random Pokémon with up to 4 random moves from its learnset.

    The species is picked uniformly from :func:`compatible_species_ids`, so
    forms without a learnset (regional variants, Megas, ...) never appear.
    Pass a seeded ``random.Random`` for reproducible results.
    """
    rng = rng or random
    database = get_database()
    species = database.species[rng.choice(database.species_ids)]
    return database.build(species, rng=rng)
