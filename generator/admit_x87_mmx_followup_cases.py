#!/usr/bin/env python3
"""Admit a second focused physical x87/MMX instruction-form batch.

This extends the captured corpus with x87 extended-memory, non-pop stores,
comparison-pop/conditional-move/control-word forms, and the remaining core
MMX packed arithmetic, logic, comparison, pack, and unpack forms.  Memory is
always a raw 512-byte bytearray image; f80 payloads are raw bit strings.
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
from generator.admit_x87_mmx_memory_cases import (
    CONDITION_SEED,
    F80_BITS,
    F80_NAMES,
    MMX_URL,
    X87_TOPS,
    X87_URL,
    _scratch,
    _scratch_bits,
    _state,
    comparison_states,
)


@dataclass(frozen=True)
class Case:
    instruction: str
    opcode: str
    url: str
    states: list[dict[str, Any]]


def x87_store_states(names: tuple[str, ...] = F80_NAMES) -> list[dict[str, Any]]:
    """Use TOP 0/3 and every requested ST0 class without rotating R slots."""
    return [
        _state(
            X87_TOPS[index & 1],
            logical_values={0: name},
            live_logicals=(0,),
            scratch_memory=_scratch(),
        )
        for index, name in enumerate(names)
    ]


def extended_load_states() -> list[dict[str, Any]]:
    return [
        _state(
            X87_TOPS[index & 1],
            live_logicals=(0,),
            scratch_memory=_scratch_bits(F80_BITS[name], 10),
        )
        for index, name in enumerate(F80_NAMES)
    ]


def comparison_pop_states() -> list[dict[str, Any]]:
    vectors = (
        ("pos_zero", "normal"),
        ("pos_zero", "neg_zero"),
        ("normal", "pos_zero"),
        ("qnan", "normal"),
    )
    return [
        _state(
            top,
            logical_values={0: lhs, 1: rhs},
            live_logicals=range(8),
            status_bits=CONDITION_SEED,
        )
        for lhs, rhs in vectors
        for top in X87_TOPS
    ]


def fcmov_states(condition_mask: int, *, invert: bool = False) -> list[dict[str, Any]]:
    """Exercise both the no-move and move paths at each required TOP."""
    flags = (condition_mask if not invert else 0, 0 if not invert else condition_mask)
    return [
        _state(
            top,
            logical_values={0: "normal", 1: "neg_zero"},
            live_logicals=range(8),
            flag=flag,
        )
        for top in X87_TOPS
        for flag in flags
    ]


def control_memory_states(*, loading: bool) -> list[dict[str, Any]]:
    controls = (0x037F, 0x0B7F)
    return [
        _state(
            top,
            live_logicals=range(8),
            scratch_memory=_scratch_bits(control, 2),
        ) | ({"x87_control": 0x037F} if loading else {"x87_control": control})
        for control in controls
        for top in X87_TOPS
    ]


def status_memory_states() -> list[dict[str, Any]]:
    return [
        _state(
            top,
            live_logicals=range(8),
            status_bits=CONDITION_SEED,
            scratch_memory=_scratch(),
        )
        for top in X87_TOPS
    ]


def status_ax_states() -> list[dict[str, Any]]:
    return [
        _state(top, live_logicals=range(8), status_bits=CONDITION_SEED)
        | {"rax": 0x1122_3344_5566_7788}
        for top in X87_TOPS
    ]


def mmx_states() -> list[dict[str, Any]]:
    """Both physical source views are requested for every MM0/MM1 operation."""
    vectors = (("normal", "qnan"), ("neg_zero", "pos_infinity"))
    return [
        _state(
            top,
            logical_values={0: dst, 1: src},
            live_logicals=range(8),
            mm_slots=(0, 1),
        )
        for dst, src in vectors
        for top in X87_TOPS
    ]


def cases() -> list[Case]:
    # qcode-dump verified each canonical spelling and x86-64 encoding.
    x87 = [
        Case("FLD extended double ptr [RBX]", "db2b", X87_URL, extended_load_states()),
        Case("FSTP extended double ptr [RBX]", "db3b", X87_URL, x87_store_states()),
        Case("FST double ptr [RBX]", "dd13", X87_URL, x87_store_states(("normal", "denormal", "pos_infinity", "qnan"))),
        Case("FIST word ptr [RBX]", "df13", X87_URL, x87_store_states(("normal", "neg_zero", "pos_infinity", "qnan"))),
        Case("FCOMPP", "ded9", X87_URL, comparison_pop_states()),
        Case("FUCOMPP", "dae9", X87_URL, comparison_pop_states()),
        Case("FCOMIP ST0, ST1", "dff1", X87_URL, comparison_states(with_flags=True)),
        Case("FUCOMIP ST0, ST1", "dfe9", X87_URL, comparison_states(with_flags=True)),
        Case("FCMOVB ST0, ST1", "dac1", X87_URL, fcmov_states(1)),
        Case("FCMOVNB ST0, ST1", "dbc1", X87_URL, fcmov_states(1, invert=True)),
        Case("FCMOVBE ST0, ST1", "dad1", X87_URL, fcmov_states(1 | 0x40)),
        Case("FCMOVU ST0, ST1", "dad9", X87_URL, fcmov_states(4)),
        Case("FNSTCW word ptr [RBX]", "d93b", X87_URL, control_memory_states(loading=False)),
        Case("FLDCW word ptr [RBX]", "d92b", X87_URL, control_memory_states(loading=True)),
        Case("FNSTSW word ptr [RBX]", "dd3b", X87_URL, status_memory_states()),
        Case("FNSTSW AX", "dfe0", X87_URL, status_ax_states()),
    ]
    mmx_opcodes = (
        ("PADDW MM0, MM1", "0ffdc1"), ("PADDD MM0, MM1", "0ffec1"),
        ("PSUBB MM0, MM1", "0ff8c1"), ("PSUBD MM0, MM1", "0ffac1"),
        ("PAND MM0, MM1", "0fdbc1"), ("PANDN MM0, MM1", "0fdfc1"),
        ("PXOR MM0, MM1", "0fefc1"), ("PCMPEQW MM0, MM1", "0f75c1"),
        ("PCMPEQD MM0, MM1", "0f76c1"), ("PCMPGTB MM0, MM1", "0f64c1"),
        ("PCMPGTW MM0, MM1", "0f65c1"), ("PCMPGTD MM0, MM1", "0f66c1"),
        ("PUNPCKLWD MM0, MM1", "0f61c1"), ("PUNPCKLDQ MM0, MM1", "0f62c1"),
        ("PUNPCKHWD MM0, MM1", "0f69c1"), ("PUNPCKHDQ MM0, MM1", "0f6ac1"),
        ("PACKSSDW MM0, MM1", "0f6bc1"), ("PACKUSWB MM0, MM1", "0f67c1"),
    )
    return x87 + [Case(instruction, opcode, MMX_URL, mmx_states()) for instruction, opcode in mmx_opcodes]


def insert(items: list[Case], dsn: str) -> list[int]:
    inserted: list[int] = []
    with open_db(dsn) as conn:
        existing = dict(conn.execute("SELECT instruction, opcode FROM test_cases"))
        for case in items:
            if case.instruction in existing:
                if existing[case.instruction] != case.opcode:
                    raise ValueError(f"{case.instruction}: database has {existing[case.instruction]}, expected {case.opcode}")
                continue
            instruction_id = insert_instruction(conn, case.instruction.split()[0], case.url, [])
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
