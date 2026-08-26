#!/usr/bin/env python3
"""Insert hardware-oracle x87 environment restore cases.

The Binit state remains a physical x87 R0..R7 file.  The images below are raw
512-byte buffers rooted at RBX: FXRSTOR's f80 slots are logical order, while
its abridged tag is physical order; FRSTOR and FLDENV carry an explicit,
physical-order full tag word.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from db import insert_instruction, insert_test_case, open_db

MEM0_ADDRESS = 0x6666_6601_0100
SCRATCH_MEMORY_SIZE = 512
X87_TOPS = (0, 3)
X87_URL = "https://www.felixcloutier.com/x86/x87-fpu"

# The restore image deliberately differs from the live file and environment.
# Its control word is PC=single and RC=up; status includes all sticky bits and
# C0/C1/C2/C3 so omitted status bits are visible in a hardware snapshot.
INITIAL_CONTROL = 0x037F
RESTORED_CONTROL = 0x087F
INITIAL_STATUS_BITS = 0x0100
RESTORED_STATUS_BITS = 0x473F
INITIAL_OPCODE = 0x0111
INITIAL_IP = 0x1111_2222
INITIAL_DP = 0x3333_4444

VALID = 0
ZERO = 1
SPECIAL = 2
EMPTY = 3

# Raw f80 bit patterns.  f80() renders them as ten little-endian bytes; no
# host float conversion is involved.
POS_ZERO = 0x0000_0000_0000_0000_0000
NEG_ZERO = 0x8000_0000_0000_0000_0000
ONE = 0x3FFF_8000_0000_0000_0000
DENORMAL = 0x0000_0000_0000_0000_0001
POS_INFINITY = 0x7FFF_8000_0000_0000_0000
NEG_INFINITY = 0xFFFF_8000_0000_0000_0000
QUIET_NAN = 0x7FFF_C000_0000_0000_0001
# Nonzero exponent with the explicit integer bit clear: unsupported f80.
UNSUPPORTED = 0x4000_4000_0000_0000_0001

# Every pre-restore R slot is distinct and differs from all restore payloads.
PRE_RESTORE_BASE = 0x4001_8000_0000_0000_0100


@dataclass(frozen=True)
class EnvironmentRestoreCase:
    instruction: str
    opcode: str
    states: list[dict[str, Any]]


def f80(value: int) -> str:
    return value.to_bytes(10, "little").hex()


def logical_to_physical(top: int, logical: int) -> int:
    assert top in X87_TOPS
    assert 0 <= logical < 8
    return (top + logical) & 7


def payloads_for_variant(variant: int) -> tuple[int, ...]:
    """Eight distinct logical payloads, including every required f80 class."""
    assert variant in (0, 1)
    # Variant 1 moves the empty tag to the qNaN payload.  Thus the abridged
    # FXSAVE tag conversion is tested independently of logical payload order.
    return (
        POS_ZERO,
        NEG_ZERO,
        ONE,
        DENORMAL,
        POS_INFINITY,
        NEG_INFINITY,
        QUIET_NAN,
        UNSUPPORTED,
    )


def logical_tag_classes(variant: int) -> tuple[int, ...]:
    """Supplied legacy tag pairs; do not derive them from payload encodings."""
    assert variant in (0, 1)
    if variant == 0:
        return (ZERO, ZERO, VALID, SPECIAL, SPECIAL, SPECIAL, SPECIAL, EMPTY)
    return (ZERO, ZERO, VALID, SPECIAL, SPECIAL, SPECIAL, EMPTY, SPECIAL)


def full_tag_word(top: int, classes: Sequence[int]) -> int:
    assert len(classes) == 8
    full = 0
    for logical, tag_class in enumerate(classes):
        assert 0 <= tag_class <= EMPTY
        full |= tag_class << (logical_to_physical(top, logical) * 2)
    return full


def abridged_tag(top: int, classes: Sequence[int]) -> int:
    return sum(
        1 << logical_to_physical(top, logical)
        for logical, tag_class in enumerate(classes)
        if tag_class != EMPTY
    )


def restored_environment(top: int, variant: int) -> dict[str, int]:
    return {
        "control": RESTORED_CONTROL,
        "status": RESTORED_STATUS_BITS | (top << 11),
        "opcode": 0x0456 + variant,
        # Keep these values within 32 bits: that is observable on hardware and
        # in the current x86 SLEIGH constructors while still testing pointers.
        "ip": 0x1020_3040 + (top << 4) + variant,
        "dp": 0x5060_7080 + (top << 4) + variant,
    }


def _write(data: bytearray, offset: int, value: int, size: int) -> None:
    data[offset:offset + size] = value.to_bytes(size, "little")


def _write_f80(data: bytearray, offset: int, value: int) -> None:
    data[offset:offset + 10] = value.to_bytes(10, "little")


def fxrstor_image(top: int, variant: int) -> str:
    """Build a 64-bit FXSAVE-format image with logical f80 payload slots."""
    fields = restored_environment(top, variant)
    classes = logical_tag_classes(variant)
    data = bytearray([0xA5] * SCRATCH_MEMORY_SIZE)
    _write(data, 0, fields["control"], 2)
    _write(data, 2, fields["status"], 2)
    _write(data, 4, abridged_tag(top, classes), 1)
    _write(data, 6, fields["opcode"], 2)
    _write(data, 8, fields["ip"], 8)
    _write(data, 16, fields["dp"], 8)
    _write(data, 24, 0x1F80, 4)  # nonzero MXCSR baseline
    for logical, payload in enumerate(payloads_for_variant(variant)):
        _write_f80(data, 32 + logical * 16, payload)
    return data.hex()


def legacy_environment_image(top: int, variant: int, *, payloads: bool) -> str:
    """Build a legacy 28-byte environment, optionally followed by f80 slots."""
    fields = restored_environment(top, variant)
    data = bytearray([0xA5] * SCRATCH_MEMORY_SIZE)
    _write(data, 0, fields["control"], 2)
    _write(data, 4, fields["status"], 2)
    _write(data, 8, full_tag_word(top, logical_tag_classes(variant)), 2)
    _write(data, 12, fields["ip"], 4)
    _write(data, 18, fields["opcode"], 2)
    _write(data, 20, fields["dp"], 4)
    if payloads:
        for logical, payload in enumerate(payloads_for_variant(variant)):
            _write_f80(data, 28 + logical * 10, payload)
    return data.hex()


def pre_restore_state(top: int, variant: int, scratch_memory: str) -> dict[str, Any]:
    """A non-default physical input file which the image must overwrite."""
    state: dict[str, Any] = {
        "rbx": MEM0_ADDRESS,
        "scratch_memory": scratch_memory,
        "x87_control": INITIAL_CONTROL,
        "x87_status": INITIAL_STATUS_BITS | (top << 11),
        "x87_top": top,
        "x87_tag": 0xFF,
        "x87_opcode": INITIAL_OPCODE + variant,
        "x87_ip": INITIAL_IP + (top << 4) + variant,
        "x87_dp": INITIAL_DP + (top << 4) + variant,
    }
    for physical in range(8):
        state[f"x87_r{physical}"] = f80(PRE_RESTORE_BASE + physical + variant * 8)
    return state


def environment_restore_cases() -> list[EnvironmentRestoreCase]:
    # Two image variants at each required TOP make four images per instruction.
    # These are qcode-dump's exact x86-64 RBX spellings.
    matrix = [(top, variant) for top in X87_TOPS for variant in (0, 1)]
    return [
        EnvironmentRestoreCase(
            "FXRSTOR [RBX]",
            "0fae0b",
            [pre_restore_state(top, variant, fxrstor_image(top, variant)) for top, variant in matrix],
        ),
        EnvironmentRestoreCase(
            "FRSTOR [RBX]",
            "dd23",
            [
                pre_restore_state(top, variant, legacy_environment_image(top, variant, payloads=True))
                for top, variant in matrix
            ],
        ),
        EnvironmentRestoreCase(
            "FLDENV [RBX]",
            "d923",
            [
                pre_restore_state(top, variant, legacy_environment_image(top, variant, payloads=False))
                for top, variant in matrix
            ],
        ),
    ]


def insert(cases: list[EnvironmentRestoreCase], dsn: str) -> list[int]:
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
    cases = environment_restore_cases()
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
