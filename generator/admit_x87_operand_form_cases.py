#!/usr/bin/env python3
"""Admit the remaining x87 scalar operand-size and destination-register forms."""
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
from generator.admit_x87_mmx_followup_cases import x87_store_states
from generator.admit_x87_mmx_memory_cases import (
    CONDITION_SEED,
    X87_TOPS,
    X87_URL,
    _scratch,
    _scratch_bits,
    _state,
)


@dataclass(frozen=True)
class Case:
    instruction: str
    opcode: str
    states: list[dict[str, Any]]


def integer_word_states(*, comparison: bool = False) -> list[dict[str, Any]]:
    return [
        _state(
            top,
            logical_values={0: "normal"},
            live_logicals=(0,),
            status_bits=CONDITION_SEED if comparison else 0,
            scratch_memory=_scratch_bits(value & 0xFFFF, 2),
        )
        for value in (-2, 0, 1, 32767)
        for top in (X87_TOPS[value & 1],)
    ]


def register_destination_states(destination: int) -> list[dict[str, Any]]:
    assert 1 <= destination < 8
    return [
        _state(
            top,
            logical_values={0: st0, destination: sti},
            live_logicals=(0, destination),
        )
        for st0, sti in (("normal", "neg_zero"), ("pos_infinity", "denormal"))
        for top in X87_TOPS
    ]


def real_memory_states(size: int, *, comparison: bool = False, pop: bool = False) -> list[dict[str, Any]]:
    # Raw f32/f64 memory bits: +1, -0, a denormal, and qNaN.  Avoid host float
    # serialization entirely at the Binit boundary.
    values = (
        (0x3F80_0000, 0x8000_0000, 0x0000_0001, 0x7FC0_0001)
        if size == 4
        else (0x3FF0_0000_0000_0000, 0x8000_0000_0000_0000, 1, 0x7FF8_0000_0000_0001)
    )
    return [
        _state(
            X87_TOPS[index & 1],
            logical_values={0: "normal"},
            live_logicals=(0,),
            status_bits=CONDITION_SEED if comparison else 0,
            scratch_memory=_scratch_bits(bits, size),
        )
        for index, bits in enumerate(values)
    ]


def cases() -> list[Case]:
    # Exact spellings/opcodes are qcode-dump's x86-64 output.  The existing
    # corpus already covers one representative ST(i) spelling for stack-only
    # forms; this batch fills distinct scalar memory widths and destination
    # direction encodings.
    integer_word_ops = (
        ("FIADD word ptr [RBX]", "de03", False),
        ("FIMUL word ptr [RBX]", "de0b", False),
        ("FICOM word ptr [RBX]", "de13", True),
        ("FICOMP word ptr [RBX]", "de1b", True),
        ("FISUB word ptr [RBX]", "de23", False),
        ("FISUBR word ptr [RBX]", "de2b", False),
        ("FIDIV word ptr [RBX]", "de33", False),
        ("FIDIVR word ptr [RBX]", "de3b", False),
    )
    real_ops = (
        ("FADD float ptr [RBX]", "d803", 4, False, False),
        ("FADD double ptr [RBX]", "dc03", 8, False, False),
        ("FMUL float ptr [RBX]", "d80b", 4, False, False),
        ("FMUL double ptr [RBX]", "dc0b", 8, False, False),
        ("FSUB float ptr [RBX]", "d823", 4, False, False),
        ("FSUB double ptr [RBX]", "dc23", 8, False, False),
        ("FSUBR float ptr [RBX]", "d82b", 4, False, False),
        ("FSUBR double ptr [RBX]", "dc2b", 8, False, False),
        ("FDIV float ptr [RBX]", "d833", 4, False, False),
        ("FDIV double ptr [RBX]", "dc33", 8, False, False),
        ("FDIVR float ptr [RBX]", "d83b", 4, False, False),
        ("FDIVR double ptr [RBX]", "dc3b", 8, False, False),
        ("FCOM float ptr [RBX]", "d813", 4, True, False),
        ("FCOM double ptr [RBX]", "dc13", 8, True, False),
        ("FCOMP float ptr [RBX]", "d81b", 4, True, True),
        ("FCOMP double ptr [RBX]", "dc1b", 8, True, True),
    )
    register_ops = (
        ("FADD ST1, ST0", "dcc1", 1),
        ("FMUL ST2", "dcca", 2),
        ("FSUBR ST1,ST0", "dce1", 1),
        ("FSUB ST1,ST0", "dce9", 1),
        ("FDIVR ST1,ST0", "dcf1", 1),
        ("FDIV ST1,ST0", "dcf9", 1),
    )
    return [
        Case("FST float ptr [RBX]", "d913", x87_store_states(("normal", "denormal", "pos_infinity", "qnan"))),
        Case("FIST dword ptr [RBX]", "db13", x87_store_states(("normal", "neg_zero", "pos_infinity", "qnan"))),
        *[Case(instruction, opcode, integer_word_states(comparison=comparison)) for instruction, opcode, comparison in integer_word_ops],
        *[Case(instruction, opcode, real_memory_states(size, comparison=comparison, pop=pop)) for instruction, opcode, size, comparison, pop in real_ops],
        *[Case(instruction, opcode, register_destination_states(destination)) for instruction, opcode, destination in register_ops],
    ]


def insert(items: list[Case], dsn: str) -> list[int]:
    inserted: list[int] = []
    with open_db(dsn) as conn:
        existing = dict(conn.execute("SELECT instruction, opcode FROM test_cases"))
        for case in items:
            if case.instruction in existing:
                if existing[case.instruction] != case.opcode:
                    raise ValueError(f"{case.instruction}: database has {existing[case.instruction]}, expected {case.opcode}")
                continue
            instruction_id = insert_instruction(conn, case.instruction.split()[0], X87_URL, [])
            inserted.append(insert_test_case(conn, case.instruction, case.opcode, instruction_id, case.states))
        conn.commit()
    return inserted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the reviewable case plan as JSON")
    parser.add_argument("--insert", action="store_true", help="insert missing cases into PostgreSQL")
    parser.add_argument("--dsn", default=os.environ.get("X86DB_DSN", "postgresql://x86db:x86db@localhost:5432/x86db"))
    args = parser.parse_args()
    items = cases()
    rendered = [{"instruction": item.instruction, "opcode": item.opcode, "states": item.states} for item in items]
    if args.output:
        args.output.write_text(json.dumps(rendered, indent=2) + "\n")
    if args.insert:
        print("inserted IDs:", insert(items, args.dsn))
    elif not args.output:
        print(json.dumps(rendered, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
