"""Builders for the x87 memory images the environment instructions consume.

`FXRSTOR`, `FRSTOR`, `FLDENV` and `FBLD` read a structured image out of memory,
so their input cannot be a swept scalar - it has to be a well-formed encoding
of a whole FPU state. These builders produce those images; they were validated
against hardware as part of the admission scripts they came from.

Images are rendered as the 512-byte `scratch_memory` transport, padded with a
recognisable fill so bytes the instruction should not touch stay visible.
"""
from __future__ import annotations

from typing import Sequence

# Fill for bytes outside the image proper, so an instruction that reads or
# writes past its own structure is visible in the result.
SCRATCH_FILL = 0xA5


MEM0_ADDRESS = 0x6666_6601_0100

SCRATCH_MEMORY_SIZE = 512


RESTORED_CONTROL = 0x087F

RESTORED_STATUS_BITS = 0x473F

VALID = 0

ZERO = 1

SPECIAL = 2

EMPTY = 3

POS_ZERO = 0x0000_0000_0000_0000_0000

NEG_ZERO = 0x8000_0000_0000_0000_0000

ONE = 0x3FFF_8000_0000_0000_0000

DENORMAL = 0x0000_0000_0000_0000_0001

POS_INFINITY = 0x7FFF_8000_0000_0000_0000

NEG_INFINITY = 0xFFFF_8000_0000_0000_0000

QUIET_NAN = 0x7FFF_C000_0000_0000_0001

UNSUPPORTED = 0x4000_4000_0000_0000_0001

def logical_to_physical(top: int, logical: int) -> int:
    assert 0 <= top < 8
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


# Packed BCD: 18 digits in 9 bytes, then 5 unused bytes, then a sign byte
# whose bit 7 is the sign. FBLD reads one; FBSTP writes one.
BCD_VALUES = (
    0,
    1,
    9,
    99,
    1234567890,
    999999999999999999,  # the largest magnitude the format holds
)


def bcd_image(value: int, *, negative: bool = False) -> str:
    """Build a scratch image holding one 80-bit packed-BCD operand."""
    assert 0 <= value <= 999_999_999_999_999_999
    data = bytearray([SCRATCH_FILL] * SCRATCH_MEMORY_SIZE)
    digits = f"{value:018d}"
    for index in range(9):
        pair = digits[16 - index * 2 : 18 - index * 2]
        data[index] = int(pair[1], 10) | (int(pair[0], 10) << 4)
    data[9] = 0x80 if negative else 0x00
    return data.hex()


def bcd_images() -> tuple[str, ...]:
    return tuple(
        bcd_image(value, negative=negative)
        for value in BCD_VALUES
        for negative in (False, True)
    )


def f80_image(payload: int) -> str:
    """Build a scratch image holding one raw f80 operand at offset zero."""
    data = bytearray([SCRATCH_FILL] * SCRATCH_MEMORY_SIZE)
    _write_f80(data, 0, payload)
    return data.hex()


def fill_image() -> str:
    """An image of pure fill, for instructions that only write memory.

    A store must overwrite the structure it owns and nothing else, so starting
    from a recognisable pattern makes both halves of that observable.
    """
    return bytes([SCRATCH_FILL] * SCRATCH_MEMORY_SIZE).hex()


X87_TOPS = (0, 3)

X87_URL = "https://www.felixcloutier.com/x86/x87-fpu"

INITIAL_CONTROL = 0x037F

INITIAL_STATUS_BITS = 0x0100

INITIAL_OPCODE = 0x0111

INITIAL_IP = 0x1111_2222

INITIAL_DP = 0x3333_4444

PRE_RESTORE_BASE = 0x4001_8000_0000_0000_0100

def f80(value: int) -> str:
    return value.to_bytes(10, "little").hex()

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
