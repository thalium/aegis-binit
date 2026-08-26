#!/usr/bin/env python3
"""Admit the remaining long-mode x87 mnemonic families absent from the corpus."""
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
from generator.admit_x87_mmx_memory_cases import (
    CONDITION_SEED,
    MEM0_ADDRESS,
    SCRATCH_MEMORY_SIZE,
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


def integer_memory_states(*, comparison: bool = False) -> list[dict[str, Any]]:
    """Raw signed dword operands for integer arithmetic and compare families."""
    return [
        _state(
            top,
            logical_values={0: "normal"},
            live_logicals=(0,),
            status_bits=CONDITION_SEED if comparison else 0,
            scratch_memory=_scratch_bits(value & 0xFFFF_FFFF, 4),
        )
        for value in (-2, 0, 1, 0x7FFF_FFFF)
        for top in (X87_TOPS[value & 1],)
    ]


def pair_states(*, condition: bool = False) -> list[dict[str, Any]]:
    vectors = (("normal", "neg_zero"), ("pos_zero", "normal"))
    return [
        _state(
            top,
            logical_values={0: st0, 1: st1},
            live_logicals=(0, 1),
            status_bits=CONDITION_SEED if condition else 0,
        )
        for st0, st1 in vectors
        for top in X87_TOPS
    ]


def all_live_states(*, status_bits: int = 0) -> list[dict[str, Any]]:
    return [
        _state(top, live_logicals=range(8), status_bits=status_bits)
        for top in X87_TOPS
    ]


def environment_store_states() -> list[dict[str, Any]]:
    return [
        _state(top, live_logicals=range(8), scratch_memory=_scratch())
        for top in X87_TOPS
    ]


def control_store_states() -> list[dict[str, Any]]:
    return [
        _state(top, live_logicals=range(8), scratch_memory=_scratch())
        | {"x87_control": control}
        for control in (0x037F, 0x0B7F)
        for top in X87_TOPS
    ]


def status_store_states() -> list[dict[str, Any]]:
    return [
        _state(top, live_logicals=range(8), status_bits=CONDITION_SEED, scratch_memory=_scratch())
        for top in X87_TOPS
    ]


def status_ax_states() -> list[dict[str, Any]]:
    return [
        _state(top, live_logicals=range(8), status_bits=CONDITION_SEED)
        | {"rax": 0x1122_3344_5566_7788}
        for top in X87_TOPS
    ]


def cases() -> list[Case]:
    # Every spelling/encoding below was decoded with qcode-dump.  The previous
    # batches already cover the other architectural x87 mnemonic families.
    integer_ops = (
        ("FIADD dword ptr [RBX]", "da03", False),
        ("FIMUL dword ptr [RBX]", "da0b", False),
        ("FICOM dword ptr [RBX]", "da13", True),
        ("FICOMP dword ptr [RBX]", "da1b", True),
        ("FISUB dword ptr [RBX]", "da23", False),
        ("FISUBR dword ptr [RBX]", "da2b", False),
        ("FIDIV dword ptr [RBX]", "da33", False),
        ("FIDIVR dword ptr [RBX]", "da3b", False),
    )
    pair_ops = (
        ("FSUBR ST0,ST1", "d8e9", False),
        ("FDIVR ST0,ST1", "d8f9", False),
        ("FADDP", "dec1", False),
        ("FMULP", "dec9", False),
        ("FSUBP", "dee9", False),
        ("FSUBRP", "dee1", False),
        ("FDIVP", "def9", False),
        ("FDIVRP", "def1", False),
        ("FCOMP", "d8d9", True),
        ("FUCOMP", "dde9", True),
    )
    return [
        *[Case(instruction, opcode, integer_memory_states(comparison=comparison)) for instruction, opcode, comparison in integer_ops],
        *[Case(instruction, opcode, pair_states(condition=condition)) for instruction, opcode, condition in pair_ops],
        Case("FFREEP ST1", "dfc1", all_live_states()),
        Case("FNOP", "d9d0", all_live_states()),
        # No-wait and waiting encodings are separate architectural mnemonics.
        Case("FNCLEX", "dbe2", all_live_states(status_bits=CONDITION_SEED | 0x3F)),
        Case("FCLEX", "9bdbe2", all_live_states(status_bits=CONDITION_SEED | 0x3F)),
        Case("FINIT", "9bdbe3", all_live_states(status_bits=CONDITION_SEED | 0x3F)),
        Case("WAIT", "9b", all_live_states(status_bits=CONDITION_SEED)),
        Case("FSTENV [RBX]", "9bd933", environment_store_states()),
        Case("FSAVE [RBX]", "9bdd33", environment_store_states()),
        Case("FSTCW word ptr [RBX]", "9bd93b", control_store_states()),
        Case("FSTSW word ptr [RBX]", "9bdd3b", status_store_states()),
        Case("FSTSW AX", "9bdfe0", status_ax_states()),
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
