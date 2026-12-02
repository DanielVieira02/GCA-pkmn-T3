#!/usr/bin/env python3
"""
Convert a Pokémon JSON file into a compact format, keeping only:

  * Gen 1 Pokémon (national dex 1-151) that are in their FINAL evolutionary
    form (i.e. they cannot evolve any further in any generation),
  * with event-only moves stripped from their learnsets.

Input (either form is accepted):

  { "charizard": { "learnset": { "acrobatics": ["9M", "9S11", "8M"], ... } }, ... }
  or
  [ { "name": "charizard", "learnset": {...} }, ... ]

Output:
  {
    "moves": ["acrobatics", ...],
    "pokemon": [ {"name": "charizard", "learnset": [0, 1, ...]}, ... ]
  }
"""

import argparse
import json
import re
import sys
from pathlib import Path


# Gen 1 Pokémon in their final evolutionary form (names normalized:
# lowercase, alphanumerics only).
FINAL_FORM_GEN1 = {
    "venusaur", "charizard", "blastoise", "butterfree", "beedrill",
    "pidgeot", "raticate", "fearow", "arbok", "raichu",
    "sandslash", "nidoqueen", "nidoking", "clefable", "ninetales",
    "wigglytuff", "vileplume", "parasect", "venomoth", "dugtrio",
    "persian", "golduck", "arcanine", "poliwrath", "alakazam",
    "machamp", "victreebel", "tentacruel", "golem", "rapidash",
    "slowbro", "farfetchd", "dodrio", "dewgong", "muk",
    "cloyster", "gengar", "hypno", "kingler", "electrode",
    "exeggutor", "marowak", "hitmonlee", "hitmonchan", "weezing",
    "kangaskhan", "seaking", "starmie", "mrmime", "jynx",
    "pinsir", "tauros", "gyarados", "lapras", "ditto",
    "vaporeon", "jolteon", "flareon", "omastar", "kabutops",
    "aerodactyl", "snorlax", "articuno", "zapdos", "moltres",
    "dragonite", "mewtwo", "mew", "golbat", "chansey", "onix", 
    "scyther", "rhydon", "seadra", "tangela", "lickitung", "porygon",
     "electabuzz", "magmar", "magneton", "primeape"
}

# Event sources look like "9S11", "8S1", etc. — digit, "S", then digits.
EVENT_SOURCE_RE = re.compile(r"^\d+S\d+$")


def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def is_event_source(source):
    return bool(EVENT_SOURCE_RE.match(source))


def strip_events(learnset):
    """Drop any move whose only sources are events."""
    out = {}
    for move, sources in learnset.items():
        non_event = [s for s in sources if not is_event_source(s)]
        if non_event:
            out[move] = non_event
    return out


def normalize_input(data):
    if isinstance(data, dict):
        return list(data.items())
    if isinstance(data, list):
        result = []
        for i, entry in enumerate(data):
            if not isinstance(entry, dict) or "name" not in entry:
                raise ValueError(f"List entry #{i} has no 'name' field")
            rest = {k: v for k, v in entry.items() if k != "name"}
            result.append((entry["name"], rest))
        return result
    raise TypeError(f"Unsupported top-level JSON type: {type(data).__name__}")


def convert(data):
    entries = normalize_input(data)

    # 1) Keep only final-form Gen 1 Pokémon, with event-only moves removed
    kept = []
    for name, entry in entries:
        if normalize_name(name) not in FINAL_FORM_GEN1:
            continue
        learnset = strip_events(entry.get("learnset", {}))
        kept.append((name, entry, learnset))

    # 2) Collect every move that survived filtering
    moves_set = set()
    for _, _, learnset in kept:
        moves_set.update(learnset.keys())
    moves = sorted(moves_set)
    move_index = {m: i for i, m in enumerate(moves)}

    # 3) Build output
    pokemon = []
    for name, entry, learnset in kept:
        indices = sorted(move_index[m] for m in learnset)
        out_entry = {"name": name, "learnset": indices}
        for k, v in entry.items():
            if k not in ("learnset", "name"):
                out_entry[k] = v
        pokemon.append(out_entry)

    return {"moves": moves, "pokemon": pokemon}


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", type=Path, help="Path to input JSON file")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Path to output JSON file (default: <input>_converted.json)")
    p.add_argument("--indent", type=int, default=2, help="Indentation (default: 2)")
    args = p.parse_args(argv)

    try:
        with args.input.open(encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"error reading {args.input}: {e}", file=sys.stderr)
        return 1

    try:
        converted = convert(data)
    except (TypeError, ValueError) as e:
        print(f"error converting: {e}", file=sys.stderr)
        return 1

    out_path = args.output or args.input.with_name(args.input.stem + "_converted.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, indent=args.indent, ensure_ascii=False)

    print(f"Wrote {len(converted['pokemon'])} Pokémon and "
          f"{len(converted['moves'])} moves to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())