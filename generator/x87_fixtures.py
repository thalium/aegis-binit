"""Shared fixtures for the remaining x87/MMX admission scripts.

These constants and state builders were factored out of the case scripts that
the `insn.json` generator now supersedes, so the scripts still needed for the
BCD and environment-image forms - the ones requiring the `scratch_memory`
transport - keep working unchanged.
"""
from __future__ import annotations

from typing import Any


MEM0_ADDRESS = 0x6666_6601_0100

SCRATCH_MEMORY_SIZE = 512

X87_TOPS = (0, 3)

X87_CONTROL = 0x037F  # all exceptions masked

X87_URL = "https://www.felixcloutier.com/x86/x87-fpu"

MMX_URL = "https://www.felixcloutier.com/x86/mmx"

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

CONDITION_SEED = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 14)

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
