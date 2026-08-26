#!/usr/bin/env python3
"""Admit x87 transcendental/BCD/conversion and MMX shift follow-up cases."""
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
from generator.admit_x87_mmx_followup_cases import mmx_states, x87_store_states
from generator.admit_x87_mmx_memory_cases import (
    MMX_URL,
    MEM0_ADDRESS,
    SCRATCH_MEMORY_SIZE,
    X87_TOPS,
    X87_URL,
    _scratch,
    _state,
)


@dataclass(frozen=True)
class Case:
    instruction: str
    opcode: str
    url: str
    states: list[dict[str, Any]]


def unary_states(*, pushes: bool) -> list[dict[str, Any]]:
    # Pushing forms retain one live source and an empty physical push target;
    # non-pushing forms also see normal, signed-zero, infinity, and qNaN.
    names = ("normal", "neg_zero") if pushes else ("normal", "neg_zero", "pos_infinity", "qnan")
    return [
        _state(
            X87_TOPS[index & 1],
            logical_values={0: name},
            live_logicals=(0,),
        )
        for index, name in enumerate(names)
    ]


def binary_pop_states() -> list[dict[str, Any]]:
    vectors = (("normal", "pos_zero"), ("normal", "neg_zero"))
    return [
        _state(
            top,
            logical_values={0: st0, 1: st1},
            live_logicals=(0, 1),
        )
        for st0, st1 in vectors
        for top in X87_TOPS
    ]


def bcd_scratch(raw: bytes) -> str:
    """A raw packed-BCD image; no host decimal or floating conversion occurs."""
    assert len(raw) == 10
    data = bytearray([0xA5] * SCRATCH_MEMORY_SIZE)
    data[:10] = raw
    return data.hex()


def fbld_states() -> list[dict[str, Any]]:
    # Little-endian packed digits with positive/negative sign bytes.
    images = (bytes.fromhex("45230100000000000000"), bytes.fromhex("45230100000000000080"))
    return [
        _state(top, live_logicals=(0,), scratch_memory=bcd_scratch(image))
        for image in images
        for top in X87_TOPS
    ]


def maskmov_states() -> list[dict[str, Any]]:
    return [
        state | {"rdi": MEM0_ADDRESS, "scratch_memory": _scratch()}
        for state in mmx_states()
    ]


def cases() -> list[Case]:
    # Spellings and opcodes were recorded from qcode-dump.
    x87 = [
        Case("F2XM1", "d9f0", X87_URL, unary_states(pushes=False)),
        Case("FYL2X", "d9f1", X87_URL, binary_pop_states()),
        Case("FPTAN", "d9f2", X87_URL, unary_states(pushes=True)),
        Case("FPATAN", "d9f3", X87_URL, binary_pop_states()),
        Case("FYL2XP1", "d9f9", X87_URL, binary_pop_states()),
        Case("FSINCOS", "d9fb", X87_URL, unary_states(pushes=True)),
        Case("FSIN", "d9fe", X87_URL, unary_states(pushes=False)),
        Case("FCOS", "d9ff", X87_URL, unary_states(pushes=False)),
        Case("FLDL2T", "d9e9", X87_URL, unary_states(pushes=True)),
        Case("FLDL2E", "d9ea", X87_URL, unary_states(pushes=True)),
        Case("FLDPI", "d9eb", X87_URL, unary_states(pushes=True)),
        Case("FLDLG2", "d9ec", X87_URL, unary_states(pushes=True)),
        Case("FLDLN2", "d9ed", X87_URL, unary_states(pushes=True)),
        Case("FBLD tword ptr [RBX]", "df23", X87_URL, fbld_states()),
        Case("FBSTP tword ptr [RBX]", "df33", X87_URL, x87_store_states(("normal", "neg_zero", "pos_infinity", "qnan"))),
        Case("FISTTP word ptr [RBX]", "df0b", X87_URL, x87_store_states(("normal", "neg_zero", "pos_infinity", "qnan"))),
        Case("FISTTP qword ptr [RBX]", "dd0b", X87_URL, x87_store_states(("normal", "neg_zero", "pos_infinity", "qnan"))),
    ]
    mmx_opcodes = (
        ("PSRLW MM0, MM1", "0fd1c1"), ("PSRLD MM0, MM1", "0fd2c1"),
        ("PSRLQ MM0, MM1", "0fd3c1"), ("PSRAW MM0, MM1", "0fe1c1"),
        ("PSRAD MM0, MM1", "0fe2c1"), ("PSLLW MM0, MM1", "0ff1c1"),
        ("PSLLD MM0, MM1", "0ff2c1"), ("PSLLQ MM0, MM1", "0ff3c1"),
        ("PADDQ MM0, MM1", "0fd4c1"), ("PMADDWD MM0, MM1", "0ff5c1"),
        ("PMULHW MM0, MM1", "0fe5c1"), ("PMULHUW MM0, MM1", "0fe4c1"),
        ("PSADBW MM0, MM1", "0ff6c1"), ("PAVGB MM0, MM1", "0fe0c1"),
        ("PAVGW MM0, MM1", "0fe3c1"),
    )
    return x87 + [Case(instruction, opcode, MMX_URL, mmx_states()) for instruction, opcode in mmx_opcodes] + [
        Case("MASKMOVQ MM0, MM1", "0ff7c1", MMX_URL, maskmov_states()),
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
