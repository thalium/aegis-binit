#!/usr/bin/env python3
"""Admit the next hardware-only physical x87/MMX memory and boundary batch.

Every memory operand uses the 512-byte ``scratch_memory`` transport at RBX.
All f80/f64 values below are raw IEEE bit patterns serialized with integer
little-endian writes; this generator never uses host floating point.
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
SCRATCH_MEMORY_SIZE = 512
X87_TOPS = (0, 3)
X87_CONTROL = 0x037F  # all exceptions masked
X87_URL = "https://www.felixcloutier.com/x86/x87-fpu"
MMX_URL = "https://www.felixcloutier.com/x86/mmx"

# Each ten-byte value is an architectural f80 bit pattern, not a Python float.
F80_BITS = {
    "pos_zero": 0x0000_0000_0000_0000_0000,
    "neg_zero": 0x8000_0000_0000_0000_0000,
    "normal": 0x3FFF_8000_0000_0000_0000,
    "denormal": 0x0000_0000_0000_0000_0001,
    "pos_infinity": 0x7FFF_8000_0000_0000_0000,
    "neg_infinity": 0xFFFF_8000_0000_0000_0000,
    "qnan": 0x7FFF_C000_0000_0000_0001,
    # A nonzero exponent and an explicitly clear integer bit is unsupported.
    "unsupported": 0x4000_4000_0000_0000_0001,
}
F80_NAMES = tuple(F80_BITS)

# The same set of observable classes at the double-precision memory boundary.
F64_BITS = (
    0x0000_0000_0000_0000,  # +0
    0x8000_0000_0000_0000,  # -0
    0x3FF0_0000_0000_0000,  # +1
    0x0000_0000_0000_0001,  # minimum denormal
    0x7FF0_0000_0000_0000,  # +infinity
    0xFFF0_0000_0000_0000,  # -infinity
    0x7FF8_0000_0000_0001,  # qNaN
)

# Seed every x87 condition bit so comparison writes (including C1 clearing)
# are visible.  FUCOMI additionally receives a nontrivial RFLAGS image.
CONDITION_SEED = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 14)
FLAG_SEED = 0x8D5


@dataclass(frozen=True)
class Case:
    instruction: str
    opcode: str
    url: str
    states: list[dict[str, Any]]


def f80(name: str) -> str:
    return F80_BITS[name].to_bytes(10, "little").hex()


def _scratch(*, value: int | None = None, size: int = 0) -> str:
    """Return a bounded raw-memory image, optionally with a little-endian word."""
    data = bytearray([0xA5] * SCRATCH_MEMORY_SIZE)
    if value is not None:
        assert size in (2, 8)
        data[:size] = value.to_bytes(size, "little", signed=value < 0)
    return data.hex()


def _scratch_bits(bits: int, size: int) -> str:
    data = bytearray([0xA5] * SCRATCH_MEMORY_SIZE)
    data[:size] = bits.to_bytes(size, "little")
    return data.hex()


def _state(
    top: int,
    *,
    logical_values: dict[int, str] | None = None,
    live_logicals: Iterable[int] = (),
    scratch_memory: str | None = None,
    status_bits: int = 0,
    flag: int | None = None,
    mm_slots: Iterable[int] = (),
) -> dict[str, Any]:
    """Build a physical file with all eight raw payload slots distinct."""
    assert top in X87_TOPS
    logical_values = logical_values or {}
    assert all(0 <= logical < 8 and name in F80_BITS for logical, name in logical_values.items())
    assert len(set(logical_values.values())) == len(logical_values)

    by_physical: dict[int, str] = {
        (top + logical) & 7: name for logical, name in logical_values.items()
    }
    remaining = iter(name for name in F80_NAMES if name not in by_physical.values())
    for physical in range(8):
        if physical not in by_physical:
            by_physical[physical] = next(remaining)

    tag = sum(1 << ((top + logical) & 7) for logical in live_logicals)
    state: dict[str, Any] = {
        "x87_control": X87_CONTROL,
        "x87_status": (top << 11) | status_bits,
        "x87_top": top,
        "x87_tag": tag,
    }
    state.update({f"x87_r{physical}": f80(by_physical[physical]) for physical in range(8)})
    if scratch_memory is not None:
        assert len(scratch_memory) == SCRATCH_MEMORY_SIZE * 2
        state["rbx"] = MEM0_ADDRESS
        state["scratch_memory"] = scratch_memory
    if flag is not None:
        state["flag"] = flag
    for physical in mm_slots:
        state[f"mm{physical}"] = int.from_bytes(
            bytes.fromhex(state[f"x87_r{physical}"])[:8], "little"
        )
    return state


def _top_variants(
    values: Iterable[str], *, scratch_for: callable, live: Iterable[int] = ()
) -> list[dict[str, Any]]:
    return [
        _state(top, live_logicals=live, scratch_memory=scratch_for(value))
        for index, value in enumerate(values)
        for top in (X87_TOPS[index & 1],)
    ]


def double_load_states() -> list[dict[str, Any]]:
    # An empty pre-push destination is tested for every IEEE f64 class.  The
    # final two states intentionally make all eight slots full for overflow.
    states = _top_variants(
        F64_BITS,
        scratch_for=lambda bits: _scratch_bits(bits, 8),
        live=(0,),
    )
    states.extend(
        _state(top, live_logicals=range(8), scratch_memory=_scratch_bits(0x3FF0_0000_0000_0000, 8))
        for top in X87_TOPS
    )
    return states


def double_store_states() -> list[dict[str, Any]]:
    return [
        _state(
            X87_TOPS[index & 1],
            logical_values={0: name},
            live_logicals=(0,),
            scratch_memory=_scratch(),
        )
        for index, name in enumerate(F80_NAMES)
    ]


def integer_load_states(size: int, values: Iterable[int]) -> list[dict[str, Any]]:
    return [
        _state(
            X87_TOPS[index & 1], live_logicals=(0,), scratch_memory=_scratch(value=value, size=size)
        )
        for index, value in enumerate(values)
    ]


def integer_store_states() -> list[dict[str, Any]]:
    # Normal, signed zero, infinity and qNaN exercise ordinary and invalid
    # conversion paths.  The rest of the file still holds every raw f80 class.
    return [
        _state(
            X87_TOPS[index & 1],
            logical_values={0: name},
            live_logicals=(0,),
            scratch_memory=_scratch(),
        )
        for index, name in enumerate(("normal", "neg_zero", "pos_infinity", "qnan"))
    ]


def comparison_states(*, with_flags: bool) -> list[dict[str, Any]]:
    # +0/-0 are raw-distinct but compare equal.  Empty ST1 adds the masked
    # stack-underflow vector while leaving its raw physical payload distinct.
    vectors = (
        ("pos_zero", "normal"),       # less than
        ("pos_zero", "neg_zero"),     # equal
        ("normal", "pos_zero"),       # greater than
        ("qnan", "normal"),           # unordered
    )
    states = [
        _state(
            top,
            logical_values={0: lhs, 1: rhs},
            live_logicals=(0, 1),
            status_bits=CONDITION_SEED,
            flag=FLAG_SEED if with_flags else None,
        )
        for lhs, rhs in vectors
        for top in X87_TOPS
    ]
    states.extend(
        _state(
            top,
            logical_values={0: "normal", 1: "unsupported"},
            live_logicals=(0,),
            status_bits=CONDITION_SEED,
            flag=FLAG_SEED if with_flags else None,
        )
        for top in X87_TOPS
    )
    return states


def mmx_memory_states(*, store: bool) -> list[dict[str, Any]]:
    words = (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210)
    return [
        _state(
            top,
            live_logicals=range(8),
            scratch_memory=_scratch_bits(word, 8),
            mm_slots=(0,),
        )
        for word in words
        for top in X87_TOPS
    ]


def cases() -> list[Case]:
    # Each spelling/opcode was decoded with qcode-dump against the current
    # x86-64 SLEIGH build.  The FUCOM encoding's canonical printer omits ST1.
    return [
        Case("FLD double ptr [RBX]", "dd03", X87_URL, double_load_states()),
        Case("FSTP double ptr [RBX]", "dd1b", X87_URL, double_store_states()),
        Case("FILD word ptr [RBX]", "df03", X87_URL, integer_load_states(2, (-32768, -1, 0, 32767))),
        Case("FISTP word ptr [RBX]", "df1b", X87_URL, integer_store_states()),
        Case("FILD qword ptr [RBX]", "df2b", X87_URL, integer_load_states(8, (-(1 << 63), -1, 0, (1 << 63) - 1))),
        Case("FISTP qword ptr [RBX]", "df3b", X87_URL, integer_store_states()),
        Case("FUCOM", "dde1", X87_URL, comparison_states(with_flags=False)),
        Case("FUCOMI ST0, ST1", "dbe9", X87_URL, comparison_states(with_flags=True)),
        Case("MOVQ MM0, qword ptr [RBX]", "0f6f03", MMX_URL, mmx_memory_states(store=False)),
        Case("MOVQ qword ptr [RBX], MM0", "0f7f03", MMX_URL, mmx_memory_states(store=True)),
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
