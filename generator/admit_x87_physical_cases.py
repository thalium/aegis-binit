#!/usr/bin/env python3
"""Insert focused physical x87/MMX Binit cases.

These cases deliberately expose only canonical ``x87_rN`` slots, physical
abridged tags, and ``x87_top``.  They exercise cross-view aliasing and the
FXSAVE environment header at TOP values 0 and 3 without introducing logical
ST fields into the corpus.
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

MEM0_ADDRESS = 0x6666_6601_0100
X87_TOPS = (0, 3)
X87_F80_VALUES = (
    "00000000000000000000",  # +0
    "0000000000000080ff3f",  # +1
    "0000000000000080ffbf",  # -1
    "00000000000000800040",  # +2
)
X87_CONTROL = 0x037F
SCRATCH_MEMORY_SIZE = 512
EMPTY_SCRATCH_MEMORY = "00" * SCRATCH_MEMORY_SIZE
X87_URL = "https://www.felixcloutier.com/x86/x87-fpu"
MMX_URL = "https://www.felixcloutier.com/x86/mmx"


@dataclass(frozen=True)
class PhysicalCase:
    instruction: str
    opcode: str
    url: str
    states: list[dict[str, Any]]


def _low64(f80: str) -> int:
    return int.from_bytes(bytes.fromhex(f80)[:8], "little")


def physical_x87_states() -> list[dict[str, Any]]:
    """Four physical files: two TOP values and two distinct R-file patterns."""
    states = []
    for top in X87_TOPS:
        for rotation in range(2):
            state: dict[str, Any] = {
                "x87_control": X87_CONTROL,
                "x87_status": top << 11,
                "x87_top": top,
                "x87_tag": 0xFF,
            }
            for physical in range(8):
                state[f"x87_r{physical}"] = X87_F80_VALUES[
                    (physical + rotation) % len(X87_F80_VALUES)
                ]
            states.append(state)
    return states


def _with_mmx_views(states: list[dict[str, Any]], physical_indices: tuple[int, ...]) -> list[dict[str, Any]]:
    out = []
    for state in states:
        state = dict(state)
        for physical in physical_indices:
            state[f"mm{physical}"] = _low64(state[f"x87_r{physical}"])
        out.append(state)
    return out


def _with_status_bits(states: list[dict[str, Any]], bits: int) -> list[dict[str, Any]]:
    return [state | {"x87_status": state["x87_status"] | bits} for state in states]


def empty_fst_destination_states(logical_destination: int) -> list[dict[str, Any]]:
    """States where ST(destination) is empty but ST0 is occupied."""
    out = []
    for state in physical_x87_states():
        destination = (state["x87_top"] + logical_destination) & 7
        out.append(state | {"x87_tag": 0xFF & ~(1 << destination)})
    return out


def single_st0_states() -> list[dict[str, Any]]:
    """TOP 0/3 files with only logical ST0 occupied, for full-tag saves."""
    out = []
    for top in X87_TOPS:
        for value in (X87_F80_VALUES[0], "0000000000000080ff7f"):  # +0, +infinity
            state: dict[str, Any] = {
                "x87_control": X87_CONTROL,
                "x87_status": top << 11,
                "x87_top": top,
                "x87_tag": 1 << top,
            }
            for physical in range(8):
                state[f"x87_r{physical}"] = "00000000000000000000"
            state[f"x87_r{top}"] = value
            out.append(state)
    return out


def physical_cases() -> list[PhysicalCase]:
    base = physical_x87_states()
    return [
        # Physical R0/R1 are supplied as both raw f80 and MMX low-64 views.
        # MOVQ writes MM0/R0 and the captured result must agree in both views.
        PhysicalCase(
            "MOVQ MM0, MM1",
            "0f6fc1",
            MMX_URL,
            _with_mmx_views(base, (0, 1)),
        ),
        # TOP-dependent logical ST2 names a physical R[(TOP + 2) & 7]. Its
        # MMX view makes the x87-write -> MMX-observe alias explicit.
        PhysicalCase(
            "FST ST2",
            "ddd2",
            X87_URL,
            [
                state
                | {
                    f"mm{(state['x87_top'] + 2) & 7}": _low64(
                        state[f"x87_r{(state['x87_top'] + 2) & 7}"]
                    )
                }
                for state in base
            ],
        ),
        # Comparisons must retain TOP while updating only condition codes.
        PhysicalCase("FCOM ST1", "d8d1", X87_URL, base),
        PhysicalCase("FXAM", "d9e5", X87_URL, base),
        # Writing a value through ST(i) must make an empty physical destination
        # occupied before an optional stack pop.
        PhysicalCase("FST ST3", "ddd3", X87_URL, empty_fst_destination_states(3)),
        PhysicalCase("FSTP ST3", "dddb", X87_URL, empty_fst_destination_states(3)),
        # These instructions define C1=0. Seed C1=1 to make that observable;
        # their other condition codes are architecturally undefined.
        PhysicalCase("FINCSTP", "d9f7", X87_URL, _with_status_bits(base, 1 << 9)),
        PhysicalCase("FDECSTP", "d9f6", X87_URL, _with_status_bits(base, 1 << 9)),
        PhysicalCase("FXCH ST1", "d9c9", X87_URL, _with_status_bits(base, 1 << 9)),
        # FXSAVE must preserve the physical file and write an environment
        # header plus logical-order f80 payloads into the raw scratch range.
        PhysicalCase(
            "FXSAVE [RBX]",
            "0fae03",
            X87_URL,
            [state | {"rbx": MEM0_ADDRESS, "scratch_memory": EMPTY_SCRATCH_MEMORY} for state in base],
        ),
        # Legacy save forms expose the full 2-bit tag word. The +0 and infinity
        # slots make zero/special classification observable at TOP 0 and 3.
        PhysicalCase(
            "FNSTENV [RBX]",
            "d933",
            X87_URL,
            [state | {"rbx": MEM0_ADDRESS, "scratch_memory": EMPTY_SCRATCH_MEMORY} for state in single_st0_states()],
        ),
        PhysicalCase(
            "FNSAVE [RBX]",
            "dd33",
            X87_URL,
            [state | {"rbx": MEM0_ADDRESS, "scratch_memory": EMPTY_SCRATCH_MEMORY} for state in single_st0_states()],
        ),
        # EMMS empties all physical tags without rotating payloads, including
        # when x87 stack TOP is nonzero.
        # Keep the redundant REX prefix used by the existing generic EMMS row,
        # so insertion remains idempotent in the shared local database.
        PhysicalCase("EMMS", "430f77", MMX_URL, base),
        # MOVD through MM0 exercises GPR -> physical R0 writes and exposes the
        # destination through both representations.
        PhysicalCase(
            "MOVD MM0, EAX",
            "0f6ec0",
            MMX_URL,
            [state | {"rax": 0x1122_3344_5566_7788, "mm0": _low64(state["x87_r0"])} for state in base],
        ),
        # The reverse MOVD observes an x87 physical slot through an MMX source.
        PhysicalCase(
            "MOVD EAX, MM1",
            "0f7ec1",
            MMX_URL,
            _with_mmx_views(base, (1,)),
        ),
        # An arithmetic MMX write reads both source slots and overwrites R0.
        PhysicalCase(
            "PADDB MM0, MM1",
            "0ffcc1",
            MMX_URL,
            _with_mmx_views(base, (0, 1)),
        ),
    ]


def insert(cases: list[PhysicalCase], dsn: str) -> list[int]:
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
            mnemonic = case.instruction.split()[0]
            instruction_id = insert_instruction(conn, mnemonic, case.url, [])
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

    cases = physical_cases()
    rendered = [
        {
            "instruction": case.instruction,
            "opcode": case.opcode,
            "states": case.states,
        }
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
