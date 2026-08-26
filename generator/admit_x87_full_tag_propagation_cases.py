#!/usr/bin/env python3
"""Insert bounded x87 full-tag propagation sequences.

Each stream restores a legacy image with deliberately supplied physical full
x87 tags, performs one stack operation, and saves the resulting full tag word
back to the same bounded scratch image.  Aegis permits up to 15 instruction
bytes, so these are still single, atomic hardware test cases.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from db import insert_instruction, insert_test_case, open_db
from generator.admit_x87_environment_restore_cases import (
    X87_TOPS,
    X87_URL,
    legacy_environment_image,
    pre_restore_state,
)


@dataclass(frozen=True)
class FullTagPropagationCase:
    instruction: str
    opcode: str
    states: list[dict[str, Any]]


def propagation_states(*, condition_flags: int | None = None) -> list[dict[str, Any]]:
    """Use the restore corpus's four full-tag images as sequence inputs."""
    states = []
    for top in X87_TOPS:
        for variant in (0, 1):
            state = pre_restore_state(
                top,
                variant,
                legacy_environment_image(top, variant, payloads=True),
            )
            if condition_flags is not None:
                state["flag"] = condition_flags
            states.append(state)
    return states


def full_tag_propagation_cases() -> list[FullTagPropagationCase]:
    # Every spelling below was decoded with qcode-dump.  FNSAVE saves the
    # operation's full legacy tag word into the same RBX-rooted scratch image.
    return [
        FullTagPropagationCase(
            "FRSTOR [RBX]; FST ST2; FNSAVE [RBX]",
            "dd23ddd2dd33",
            propagation_states(),
        ),
        FullTagPropagationCase(
            "FRSTOR [RBX]; FSTP ST2; FNSAVE [RBX]",
            "dd23dddadd33",
            propagation_states(),
        ),
        FullTagPropagationCase(
            "FRSTOR [RBX]; FLD ST2; FNSAVE [RBX]",
            "dd23d9c2dd33",
            propagation_states(),
        ),
        FullTagPropagationCase(
            "FRSTOR [RBX]; FXCH ST3; FNSAVE [RBX]",
            "dd23d9cbdd33",
            propagation_states(),
        ),
        FullTagPropagationCase(
            "FRSTOR [RBX]; FADD ST0, ST2; FNSAVE [RBX]",
            "dd23d8c2dd33",
            propagation_states(),
        ),
        # CF=1 makes FCMOVB copy logical ST3 (a supplied special tag) to ST0.
        FullTagPropagationCase(
            "FRSTOR [RBX]; FCMOVB ST0, ST3; FNSAVE [RBX]",
            "dd23dac3dd33",
            propagation_states(condition_flags=1),
        ),
    ]


def insert(cases: list[FullTagPropagationCase], dsn: str) -> list[int]:
    inserted: list[int] = []
    with open_db(dsn) as conn:
        existing = {
            instruction: opcode
            for instruction, opcode in conn.execute("SELECT instruction, opcode FROM test_cases")
        }
        for case in cases:
            existing_opcode = existing.get(case.instruction)
            if existing_opcode is not None:
                if existing_opcode != case.opcode:
                    raise ValueError(
                        f"{case.instruction}: database has {existing_opcode}, expected {case.opcode}"
                    )
                continue
            instruction_id = insert_instruction(conn, "FRSTOR", X87_URL, [])
            inserted.append(insert_test_case(
                conn, case.instruction, case.opcode, instruction_id, case.states
            ))
        conn.commit()
    return inserted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the reviewable case plan as JSON")
    parser.add_argument("--insert", action="store_true", help="insert missing cases into PostgreSQL")
    parser.add_argument(
        "--dsn",
        default=os.environ.get("X86DB_DSN", "postgresql://x86db:x86db@localhost:5432/x86db"),
    )
    args = parser.parse_args()
    cases = full_tag_propagation_cases()
    rendered = [
        {"instruction": case.instruction, "opcode": case.opcode, "states": case.states}
        for case in cases
    ]
    if args.output:
        args.output.write_text(json.dumps(rendered, indent=2) + "\n")
    if args.insert:
        print("inserted IDs:", insert(cases, args.dsn))
    elif not args.output:
        print(json.dumps(rendered, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
