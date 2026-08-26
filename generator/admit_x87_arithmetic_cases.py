#!/usr/bin/env python3
"""Insert x87 arithmetic and conversion differential cases.

The states vary x87 rounding control (RC), precision control (PC), physical
TOP, exceptional operands, integer conversion, and f32 memory narrowing.  The
script only inserts inputs; Aegis is the hardware oracle for every output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from db import insert_instruction, insert_test_case, open_db

MEM0_ADDRESS = 0x6666_6601_0100
X87_TOPS = (0, 3)
# Exception masks plus x87's reserved bit 6, matching the architectural reset
# control word except for PC/RC, which this corpus deliberately varies.
CONTROL_BASE = 0x007F
ROUNDING_CONTROLS = (0x0000, 0x0400, 0x0800, 0x0C00)
PRECISION_CONTROLS = (0x0000, 0x0200, 0x0300)  # 24, 53, and 64 bits
X87_URL = "https://www.felixcloutier.com/x86/x87-fpu"
SCRATCH_MEMORY_SIZE = 512

# Raw f80 bits, rendered as little-endian bytes at the Binit boundary.
ZERO = 0x0000_0000_0000_0000_0000
ONE = 0x3FFF_8000_0000_0000_0000
NEG_ONE = 0xBFFF_8000_0000_0000_0000
THREE = 0x4000_C000_0000_0000_0000
ONE_HALF = 0x3FFF_C000_0000_0000_0000
NEG_ONE_HALF = 0xBFFF_C000_0000_0000_0000
HALF_EXTENDED_ULP = 0x3FBF_8000_0000_0000_0000
HALF_DOUBLE_ULP = 0x3FCA_8000_0000_0000_0000
HALF_SINGLE_ULP = 0x3FE7_8000_0000_0000_0000
ONE_PLUS_2_NEG_32 = 0x3FFF_8000_0000_8000_0000
ONE_PLUS_HALF_SINGLE_ULP = 0x3FFF_8000_0080_0000_0000
INFINITY = 0x7FFF_8000_0000_0000_0000
QUIET_NAN = 0x7FFF_C000_0000_0000_0000
DENORMAL = 0x0000_0000_0000_0000_0001


@dataclass(frozen=True)
class ArithmeticCase:
    instruction: str
    opcode: str
    states: list[dict[str, Any]]


def f80(value: int) -> str:
    return value.to_bytes(10, "little").hex()


def scratch(*, i32: int | None = None, f32_bits: int | None = None) -> str:
    """Build the exact 512-byte transport image rooted at RBX/MEM0."""
    assert (i32 is None) != (f32_bits is None)
    data = bytearray([0xA5] * SCRATCH_MEMORY_SIZE)
    if i32 is not None:
        data[:4] = i32.to_bytes(4, "little", signed=True)
    else:
        assert f32_bits is not None
        data[:4] = f32_bits.to_bytes(4, "little")
    return data.hex()


def control_words(*, precision: bool) -> Iterable[int]:
    pcs = PRECISION_CONTROLS if precision else (0x0300,)
    for pc in pcs:
        for rc in ROUNDING_CONTROLS:
            yield CONTROL_BASE | pc | rc


def state(
    top: int,
    control: int,
    logical_values: dict[int, int],
    *,
    scratch_memory: str | None = None,
) -> dict[str, Any]:
    """Create a canonical physical file with only listed logical slots live."""
    assert top in X87_TOPS
    out: dict[str, Any] = {
        "x87_control": control,
        "x87_status": top << 11,
        "x87_top": top,
        "x87_tag": 0,
    }
    for physical in range(8):
        out[f"x87_r{physical}"] = f80(ZERO)
    for logical, value in logical_values.items():
        physical = (top + logical) & 7
        out[f"x87_r{physical}"] = f80(value)
        out["x87_tag"] |= 1 << physical
    if scratch_memory is not None:
        out["rbx"] = MEM0_ADDRESS
        out["scratch_memory"] = scratch_memory
    return out


def arithmetic_states(vectors: Iterable[tuple[int, int]], *, precision: bool = True) -> list[dict[str, Any]]:
    return [
        state(top, control, {0: lhs, 1: rhs})
        for lhs, rhs in vectors
        for top in X87_TOPS
        for control in control_words(precision=precision)
    ]


def rounded_integer_states(values: Iterable[int]) -> list[dict[str, Any]]:
    return [
        state(top, control, {0: value})
        for value in values
        for top in X87_TOPS
        for control in control_words(precision=False)
    ]


def memory_states(
    values: Iterable[tuple[dict[int, int], str]], *, precision: bool
) -> list[dict[str, Any]]:
    return [
        state(top, control, logical_values, scratch_memory=image)
        for logical_values, image in values
        for top in X87_TOPS
        for control in control_words(precision=precision)
    ]


def arithmetic_cases() -> list[ArithmeticCase]:
    return [
        # Exact half-ULP addends expose RC at all three PC widths.  The final
        # vectors make invalid and denormal-operand status visible under masks.
        ArithmeticCase(
            "FADD ST0, ST1",
            "d8c1",
            arithmetic_states([
                (ONE, HALF_EXTENDED_ULP),
                (ONE, HALF_DOUBLE_ULP),
                (ONE, HALF_SINGLE_ULP),
            ])
            + [state(top, CONTROL_BASE | 0x0300, {0: INFINITY, 1: NEG_INFINITY})
               for top in X87_TOPS]
            + [state(top, CONTROL_BASE | 0x0300, {0: ONE, 1: DENORMAL})
               for top in X87_TOPS],
        ),
        ArithmeticCase(
            "FSUB ST0,ST1",
            "d8e1",
            arithmetic_states([
                (ONE, HALF_EXTENDED_ULP),
                (ONE, HALF_DOUBLE_ULP),
                (ONE, HALF_SINGLE_ULP),
            ]),
        ),
        ArithmeticCase(
            "FMUL ST1",
            "d8c9",
            arithmetic_states([(ONE_PLUS_2_NEG_32, ONE_PLUS_2_NEG_32)]),
        ),
        ArithmeticCase(
            "FDIV ST0,ST1",
            "d8f1",
            arithmetic_states([(ONE, THREE)])
            + [
                state(top, CONTROL_BASE | 0x0300, {0: numerator, 1: denominator})
                for numerator, denominator in ((ONE, ZERO), (ZERO, ZERO), (INFINITY, INFINITY))
                for top in X87_TOPS
            ],
        ),
        ArithmeticCase("FRNDINT", "d9fc", rounded_integer_states((ONE_HALF, NEG_ONE_HALF))),
        # FILD's integer is deliberately not exactly representable at PC=24.
        ArithmeticCase(
            "FILD dword ptr [RBX]",
            "db03",
            memory_states([
                ({}, scratch(i32=(1 << 24) + 1)),
                ({}, scratch(i32=-((1 << 24) + 1))),
            ], precision=True),
        ),
        ArithmeticCase(
            "FISTP dword ptr [RBX]",
            "db1b",
            memory_states([
                ({0: ONE_HALF}, scratch(i32=0)),
                ({0: NEG_ONE_HALF}, scratch(i32=0)),
            ], precision=False),
        ),
        ArithmeticCase(
            "FISTTP dword ptr [RBX]",
            "db0b",
            memory_states([
                ({0: ONE_HALF}, scratch(i32=0)),
                ({0: NEG_ONE_HALF}, scratch(i32=0)),
            ], precision=False),
        ),
        # Typed load/store transport verifies f32 widening and narrowing.  The
        # store operand is halfway between f32 values so RC selects the result.
        ArithmeticCase(
            "FLD float ptr [RBX]",
            "d903",
            memory_states([
                ({}, scratch(f32_bits=0x3F80_0000)),
                ({}, scratch(f32_bits=0x0000_0001)),
                ({}, scratch(f32_bits=0x7FC0_0001)),
            ], precision=False),
        ),
        ArithmeticCase(
            "FSTP float ptr [RBX]",
            "d91b",
            memory_states([
                ({0: ONE_PLUS_HALF_SINGLE_ULP}, scratch(f32_bits=0)),
                ({0: INFINITY}, scratch(f32_bits=0)),
            ], precision=False),
        ),
        ArithmeticCase(
            "FCOM ST2",
            "d8d2",
            [
                state(top, CONTROL_BASE | 0x0300, {0: lhs, 2: rhs})
                for lhs, rhs in ((NEG_ONE, ONE), (ONE, ONE), (ONE, NEG_ONE), (QUIET_NAN, ONE))
                for top in X87_TOPS
            ],
        ),
    ]


# Named separately to make the invalid +infinity/-infinity vector read clearly
# in the case table above.
NEG_INFINITY = 0xFFFF_8000_0000_0000_0000


def insert(cases: list[ArithmeticCase], dsn: str) -> list[int]:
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
            instruction_id = insert_instruction(conn, case.instruction.split()[0], X87_URL, [])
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
    cases = arithmetic_cases()
    if args.output:
        args.output.write_text(json.dumps([
            {"instruction": case.instruction, "opcode": case.opcode, "states": case.states}
            for case in cases
        ], indent=2) + "\n")
    if args.insert:
        print("inserted IDs:", insert(cases, args.dsn))
    elif not args.output:
        print(json.dumps([
            {"instruction": case.instruction, "opcode": case.opcode, "states": case.states}
            for case in cases
        ], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
