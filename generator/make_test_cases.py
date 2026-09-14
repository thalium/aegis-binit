#!/usr/bin/env python3
from __future__ import annotations

import itertools
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__:
    from .insn_parser import parse_instruction_json
else:
    from insn_parser import parse_instruction_json

MASK64 = (1 << 64) - 1

FIRE_START_ADDRESS = 0x_6666_6666_1000

TEST_MEMORY_ADDRESS = 0x_6666_6601_0100
# String instructions need distinct source and destination locations. Keep both
# words in the already-mapped test page used by Aegis.
TEST_STRING_SOURCE_ADDRESS = TEST_MEMORY_ADDRESS
TEST_STRING_DEST_ADDRESS = 0x_6666_6601_0200
TEST_RBP = 0x_6666_6601_0300

TEST_REL_ADDRESS = 0x_6666_6666_1042
CONTROL_FLOW_TARGET_VALUES = (TEST_REL_ADDRESS,)

BASE_DISPLACEMENTS = (0x0, 0x20, -0x20)
SIB_DISPLACEMENTS = (0x0, 0x20, -0x20)
SIB_SCALES = (1,)

MEMORY_BASE_REG = "r8"
MEMORY_INDEX_REG = "r9"
MEMORY_INDEX_VALUE = 3

REG_VALUES = [
    0x00,
    0x01,
    0x02,
    0x03,
    # 0x3F,
    # 0x40,
    # 0x41,
    0x7E,
    0x7F,
    0x80,
    0x81,
    0x82,
    # 0xBF,
    # 0xC0,
    # 0xC1,
    # 0xFC,
    0xFD,
    0xFE,
    0xFF,
    0xFF00,
    0xFF01,
    0xFF02,
    # 0xFF03,
    # 0xFF3F,
    # 0xFF40,
    # 0xFF41,
    # 0xFF7E,
    # 0xFF7F,
    0xFF80,
    # 0xFF81,
    # 0xFF82,
    # 0xFFBF,
    # 0xFFC0,
    # 0xFFC1,
    # 0xFFFC,
    # 0xFFFD,
    0xFFFE,
    0xFFFF,
    0xFFFFFF00,
    0xFFFFFF01,
    0xFFFFFF02,
    # 0xFFFFFF03,
    # 0xFFFFFF3F,
    # 0xFFFFFF40,
    # 0xFFFFFF41,
    # 0xFFFFFF7E,
    # 0xFFFFFF7F,
    0xFFFFFF80,
    # 0xFFFFFF81,
    # 0xFFFFFF82,
    # 0xFFFFFFBF,
    # 0xFFFFFFC0,
    # 0xFFFFFFC1,
    # 0xFFFFFFFC,
    # 0xFFFFFFFD,
    0xFFFFFFFE,
    0xFFFFFFFF,
    0xFFFFFFFFFFFFFF00,
    0xFFFFFFFFFFFFFF01,
    0xFFFFFFFFFFFFFF02,
    # 0xFFFFFFFFFFFFFF03,
    # 0xFFFFFFFFFFFFFF3F,
    # 0xFFFFFFFFFFFFFF40,
    # 0xFFFFFFFFFFFFFF41,
    # 0xFFFFFFFFFFFFFF7E,
    # 0xFFFFFFFFFFFFFF7F,
    0xFFFFFFFFFFFFFF80,
    # 0xFFFFFFFFFFFFFF81,
    # 0xFFFFFFFFFFFFFF82,
    # 0xFFFFFFFFFFFFFFBF,
    # 0xFFFFFFFFFFFFFFC0,
    # 0xFFFFFFFFFFFFFFC1,
    # 0xFFFFFFFFFFFFFFFC,
    # 0xFFFFFFFFFFFFFFFD,
    0xFFFFFFFFFFFFFFFE,
    0xFFFFFFFFFFFFFFFF,
]

THREE_OPERAND_REG_VALUES = tuple(
    value for value in REG_VALUES if value <= 0xFF or value >= 0xFFFFFFFFFFFFFF00
)

MANY_OPERAND_VALUES = (0x00, 0x01, MASK64)

# --- MMX ---------------------------------------------------------------------
# Lane-boundary patterns. Packed operations are only interesting where lanes
# straddle their own signed/unsigned limits, so every value carries distinct
# byte, word, and dword lanes rather than a single 64-bit magnitude.
MMX_LANE_VALUES = (
    0x0000000000000000,
    0xFFFFFFFFFFFFFFFF,
    0x0101010101010101,
    0x7F7F7F7F7F7F7F7F,  # per-byte signed max: +1 saturates
    0x8080808080808080,  # per-byte signed min: -1 saturates
    0x00FF00FF00FF00FF,
    0x0102040810204080,
    0x7FFF80000001FFFF,  # word-lane boundaries
    0x7FFFFFFF80000000,  # dword-lane boundaries
    0xFFFE0002FFFF0001,  # small +/- values astride each word lane
    0x8000000000000001,
    0x0180017F80FF7F01,  # mixed sign per byte
)

# The general-purpose magnitudes remain worth sweeping: they exercise a single
# populated low lane against an otherwise zero register. `dict.fromkeys` keeps
# insertion order while dropping the values the two pools share.
MMX_VALUES = tuple(dict.fromkeys((*MMX_LANE_VALUES, *REG_VALUES)))

# --- SSE / SSE2 --------------------------------------------------------------
# XMM registers are 128 bits, so every value here is a bit pattern held as an
# integer and transported as 32 hexadecimal digits. The pool has three parts.
#
# 1. Every MMX lane-boundary pattern widened to 128 bits by repeating it in
#    both quadwords, so the byte/word/dword lane boundaries the packed integer
#    operations care about are present in both halves.
# 2. A few asymmetric vectors - one populated quadword against a zero one -
#    which are the only patterns that catch a lift that treats the register as
#    a single 128-bit scalar or that swaps the two halves.
# 3. Float lane vectors: the IEEE-754 exceptional classes replicated across
#    four f32 lanes and across two f64 lanes, plus mixed-class vectors, so a
#    packed float operation meets a different class in each lane.
SSE_F32_SPECIALS = (
    0x00000000,  # +0
    0x80000000,  # -0
    0x3F800000,  # 1.0
    0xBF800000,  # -1.0
    0x3F000000,  # 0.5
    0x7F800000,  # +inf
    0xFF800000,  # -inf
    0x7FC00000,  # quiet NaN
    0x7F800001,  # signalling NaN
    0x00000001,  # smallest denormal
    0x7F7FFFFF,  # largest normal
)

SSE_F64_SPECIALS = (
    0x0000000000000000,  # +0
    0x8000000000000000,  # -0
    0x3FF0000000000000,  # 1.0
    0xBFF0000000000000,  # -1.0
    0x3FE0000000000000,  # 0.5
    0x7FF0000000000000,  # +inf
    0xFFF0000000000000,  # -inf
    0x7FF8000000000000,  # quiet NaN
    0x7FF0000000000001,  # signalling NaN
    0x0000000000000001,  # smallest denormal
    0x7FEFFFFFFFFFFFFF,  # largest normal
)


def _f32x4(lanes: tuple[int, int, int, int]) -> int:
    """Packs four f32 encodings into a 128-bit vector, lane 0 lowest."""
    value = 0
    for index, lane in enumerate(lanes):
        value |= (lane & 0xFFFFFFFF) << (32 * index)
    return value


def _f64x2(lanes: tuple[int, int]) -> int:
    value = 0
    for index, lane in enumerate(lanes):
        value |= (lane & MASK64) << (64 * index)
    return value


# Mixed-class vectors: a single operation meets a different exceptional class
# in every lane, which uniform replication can never produce.
XMM_MIXED_VALUES = (
    _f32x4((0x00000000, 0xFF800000, 0x7FC00000, 0x3F800000)),
    _f32x4((0x7F800001, 0x00000001, 0x7F7FFFFF, 0x80000000)),
    _f64x2((0x7FF0000000000001, 0x7FEFFFFFFFFFFFFF)),
)

XMM_VALUES = tuple(
    dict.fromkeys(
        (
            # 1. MMX lane patterns doubled into both quadwords.
            *(value | (value << 64) for value in MMX_LANE_VALUES),
            # 2. Asymmetric halves.
            0x0102040810204080,  # low lane only
            0x0102040810204080 << 64,  # high lane only
            0xFFFFFFFFFFFFFFFF,  # low lane all-ones, high lane zero
            # 3. Replicated float lanes.
            *(_f32x4((value,) * 4) for value in SSE_F32_SPECIALS),
            *(_f64x2((value,) * 2) for value in SSE_F64_SPECIALS),
            *XMM_MIXED_VALUES,
        )
    )
)

MASK128 = (1 << 128) - 1

# --- AVX / AVX2 --------------------------------------------------------------
# YMM registers are 256 bits, transported as 64 hexadecimal digits. Every XMM
# pattern is doubled into both 128-bit halves, so the lane boundaries and the
# float classes reach the upper half a VEX.256 form computes on; the
# asymmetric vectors are the only ones that catch a lift confusing the two
# halves, and the mixed vectors meet a different float class in every lane.


def _ymm_from_halves(low: int, high: int) -> int:
    return (low & MASK128) | ((high & MASK128) << 128)


def _f32x8(lanes: tuple[int, ...]) -> int:
    assert len(lanes) == 8
    return _ymm_from_halves(_f32x4(lanes[:4]), _f32x4(lanes[4:]))


def _f64x4(lanes: tuple[int, ...]) -> int:
    assert len(lanes) == 4
    return _ymm_from_halves(_f64x2(lanes[:2]), _f64x2(lanes[2:]))


YMM_VALUES = tuple(
    dict.fromkeys(
        (
            # 1. XMM patterns doubled into both halves.
            *(_ymm_from_halves(value, value) for value in XMM_VALUES),
            # 2. Asymmetric halves.
            _ymm_from_halves(0x0102040810204080 | (0x0102040810204080 << 64), 0),
            _ymm_from_halves(0, 0x0102040810204080 | (0x0102040810204080 << 64)),
            _ymm_from_halves(MASK128, 0),
            # 3. A different float class in every lane.
            _f32x8(SSE_F32_SPECIALS[:8]),
            _f32x8(SSE_F32_SPECIALS[3:11]),
            _f64x4(SSE_F64_SPECIALS[:4]),
            _f64x4(SSE_F64_SPECIALS[5:9]),
        )
    )
)

# A VEX-encoded register destination is always written in full: the
# instruction never reads it and bits above the operand width are zeroed. It
# is seeded with one value instead of swept - a sweep would multiply every
# three-operand case by the pool for nothing - and the seed has a distinct
# byte in every position so a lane or an upper half the lift leaves alone
# shows up as the seed byte.
YMM_DEST_SEED = int.from_bytes(bytes(range(0x20, 0x40)), "little")

# VEX forms whose first operand is a source, not the written destination:
# compares that only set flags or an implicit register, and the RDI-relative
# masked store.
AVX_SOURCE_FIRST_OPERAND_OPS = frozenset(
    {
        "VPTEST",
        "VCOMISS",
        "VCOMISD",
        "VUCOMISS",
        "VUCOMISD",
        "VMASKMOVDQU",
        "VPCMPESTRI",
        "VPCMPESTRM",
        "VPCMPISTRI",
        "VPCMPISTRM",
    }
)

# Blend and masked-move masks: only the sign bit of each lane is consulted,
# so a mask operand sweeps a few lane-select patterns instead of the whole
# pool. Operand index of the mask per instruction.
AVX_MASK_OPERANDS = {
    "VBLENDVPS": 3,
    "VBLENDVPD": 3,
    "VPBLENDVB": 3,
    "VMASKMOVPS": 1,
    "VMASKMOVPD": 1,
    "VPMASKMOVD": 1,
    "VPMASKMOVQ": 1,
}

YMM_MASK_VALUES = (
    0,
    (1 << 256) - 1,
    int.from_bytes(bytes([0x80, 0x00] * 16), "little"),  # alternate bytes
    int.from_bytes(bytes([0x00] * 4 + [0x80] * 4) * 4, "little"),  # alternate dwords
    int.from_bytes(bytes([0x80] * 8 + [0x00] * 8) * 2, "little"),  # alternate qwords
    _ymm_from_halves(MASK128, 0),  # low half only
    _ymm_from_halves(0, MASK128),  # high half only
)

# The VEX compares take all 32 predicates, the legacy forms only 8.
AVX_CMP_PREDICATE_OPS = frozenset({"VCMPPS", "VCMPPD", "VCMPSS", "VCMPSD"})

AVX_CMP_PREDICATE_VALUES = tuple(range(32))

# Compares produce no rounded result: of the MXCSR controls only DAZ can
# change what they see, so their sweep is the default word and DAZ.
AVX_COMPARE_MXCSR_OPS = AVX_CMP_PREDICATE_OPS | frozenset(
    {"VCOMISS", "VCOMISD", "VUCOMISS", "VUCOMISD"}
)

# MXCSR sweep for floating-point SSE forms. Every exception is masked, so no
# #XM is raised and the difference between the words is purely the rounding
# mode and the denormal handling.
# SSE compare predicates. The imm8 selector only has eight defined encodings;
# anything above 7 is reserved and the assembler rejects it, so the general
# immediate pool cannot be used here.
CMP_PREDICATE_OPS = frozenset(
    {"CMPPS", "CMPPD", "CMPSS", "CMPSD"}
)

CMP_PREDICATE_VALUES = tuple(range(8))

# Instructions whose implicit outputs are whole registers: ECX is zero-extended
# into RCX, XMM0 is fully replaced and all six arithmetic flags are written, so
# no initial value can leak through. Their implicit write-only registers and
# flags are pinned to one seed instead of swept.
# Sweeping them multiplied the m128 forms - already 38 x 38 x 9 length pairs x
# 8 flag words, each carrying a 512-byte scratch image - past Postgres's
# 256 MB jsonb row limit for nothing.
WHOLE_REGISTER_WRITE_OPS = frozenset(
    {
        "PCMPESTRI",
        "PCMPESTRM",
        "PCMPISTRI",
        "PCMPISTRM",
        "VPCMPESTRI",
        "VPCMPESTRM",
        "VPCMPISTRI",
        "VPCMPISTRM",
    }
)

MXCSR_DEFAULT = 0x1F80
MXCSR_VALUES = (
    0x1F80,  # round nearest, all exceptions masked
    0x3F80,  # RC = round down
    0x5F80,  # RC = round up
    0x7F80,  # RC = round toward zero
    0x9F80,  # flush-to-zero
    0x1FC0,  # denormals-are-zero
)

MXCSR_DAZ = 0x1FC0

# --- x87 ---------------------------------------------------------------------
# Raw 80-bit encodings, held as integers; the serializer renders them as the
# 20 hexadecimal digits the Aegis client requires.
X87_POS_ZERO = 0x0000_0000000000000000
X87_NEG_ZERO = 0x8000_0000000000000000
X87_POS_ONE = 0x3FFF_8000000000000000
X87_NEG_ONE = 0xBFFF_8000000000000000
X87_POS_HALF = 0x3FFE_8000000000000000
X87_POS_TWO = 0x4000_8000000000000000
X87_DENORMAL = 0x0000_0000000000000001
X87_POS_INF = 0x7FFF_8000000000000000
X87_NEG_INF = 0xFFFF_8000000000000000
X87_QUIET_NAN = 0x7FFF_C000000000000000
X87_SIGNALING_NAN = 0x7FFF_8000000000000001
X87_INDEFINITE = 0xFFFF_C000000000000000
X87_LARGEST_NORMAL = 0x7FFE_FFFFFFFFFFFFFFFF
X87_UNNORMAL = 0x3FFF_0000000000000000  # clear integer bit: invalid on x87

X87_F80_VALUES = (
    X87_POS_ZERO,
    X87_NEG_ZERO,
    X87_POS_ONE,
    X87_NEG_ONE,
    X87_POS_HALF,
    X87_POS_TWO,
    X87_DENORMAL,
    X87_POS_INF,
    X87_NEG_INF,
    X87_QUIET_NAN,
    X87_SIGNALING_NAN,
    X87_INDEFINITE,
    X87_LARGEST_NORMAL,
    X87_UNNORMAL,
)

# Control word: bit 6 is reserved-set, bits 0..5 mask IE/DE/ZE/OE/UE/PE,
# bits 8..9 are precision control, bits 10..11 rounding control.
X87_CONTROL_RESET = 0x037F
X87_CONTROL_VALUES = (
    0x037F,  # round nearest, 64-bit precision, all exceptions masked
    0x077F,  # round down
    0x0B7F,  # round up
    0x0F7F,  # round toward zero
    0x007F,  # 24-bit precision
    0x027F,  # 53-bit precision
    0x037E,  # invalid-operation exception unmasked
    0x037B,  # zero-divide exception unmasked
    0x0340,  # all exceptions unmasked
)

# Status word: TOP is bits 11..13; C0/C1/C2/C3 are bits 8, 9, 10 and 14. The
# condition codes are preset non-zero so an implementation that fails to
# overwrite them is caught rather than passing on a zeroed field.
X87_STATUS_VALUES = (
    0x0000,
    0x0800,  # TOP=1
    0x1800,  # TOP=3
    0x3800,  # TOP=7
    0x4700,  # C0..C3 preset, TOP=0
    0x0001,  # IE already pending
    0x0020,  # PE already pending
)

# Abridged FXSAVE tag byte, in physical-slot order: bit N set means R(N) holds
# a value. Empty slots drive the stack underflow paths.
X87_TAG_VALUES = (0x00, 0xFF, 0x0F, 0xAA)

FLAG_VALUES = [
    0x0000,
    0x0001,
    0x0004,
    0x0010,
    0x0040,
    0x0080,
    0x0800,
    0x08D5,
]
# Forward and reverse direction cases for implicit string addresses. Use a
# compact value domain because two independently-addressed memory words vary.
STRING_FLAG_VALUES = (0x0000, 0x0400)
STRING_MEMORY_VALUES = (0x00, 0x01, MASK64)

GENERIC_REGISTERS = {
    8: ("al", "bl", "cl", "dl"),
    16: ("ax", "bx", "cx", "dx"),
    32: ("eax", "ebx", "ecx", "edx"),
    64: ("rax", "rbx", "rcx", "rdx"),
}

FIXED_REGISTER_BITS = {
    "al": 8,
    "ax": 16,
    "eax": 32,
    "rax": 64,
    "cl": 8,
    "dx": 16,
}

# Keystone does not assemble these zero-operand string mnemonics consistently
# in 64-bit mode. Their compact architectural encodings are unambiguous.
STRING_OPCODES = {
    "CMPSB": "a6", "CMPSW": "66a7", "CMPSD": "a7", "CMPSQ": "48a7",
    "LODSB": "ac", "LODSW": "66ad", "LODSD": "ad", "LODSQ": "48ad",
    "MOVSB": "a4", "MOVSW": "66a5", "MOVSD": "a5", "MOVSQ": "48a5",
    "SCASB": "ae", "SCASW": "66af", "SCASD": "af", "SCASQ": "48af",
    "STOSB": "aa", "STOSW": "66ab", "STOSD": "ab", "STOSQ": "48ab",
}

PTR_PREFIX = {
    8: "byte ptr ",
    16: "word ptr ",
    32: "dword ptr ",
    64: "qword ptr ",
    128: "xmmword ptr ",
    256: "ymmword ptr ",
}

# MMX register operands. `mm` selects a distinct register per operand index so
# a two-operand form reads and writes different registers.
MMX_REGISTERS = ("mm0", "mm1", "mm2", "mm3")

# XMM register operands, selected per operand index exactly like `mm`, so a
# two-operand form reads and writes different registers. xmm0 is left out:
# BLENDV*/PBLENDVB read it as the implicit mask and PCMP{E,I}STRM write it,
# and an explicit operand landing on the same register would fold the mask
# into the destination and hide the semantics under test.
XMM_REGISTERS = ("xmm1", "xmm2", "xmm3", "xmm4")

# YMM register operands follow the same per-index selection. A VEX-encoded
# `xmm` operand also names its `ymmN` state field: the instruction zeroes the
# upper half of the destination, which is only observable when the state
# carries all 256 bits.
YMM_REGISTERS = ("ymm1", "ymm2", "ymm3", "ymm4")

# Combined register-or-memory SSE operand tokens, mapped to their width in
# bits. They expand the way `r/m64` does: one register variant plus the
# addressing forms, except that the memory side rides `scratch_memory`.
XMM_MEMORY_TOKENS = {
    "xmm/m128": 128,
    "xmm/m64": 64,
    "xmm/m32": 32,
    "xmm/m16": 16,
    "xmm/m8": 8,
}

YMM_MEMORY_TOKENS = {
    "ymm/m256": 256,
}

# Memory-only 128-bit operands (LDDQU, MOVNTDQA, CMPXCHG16B). They have no
# register alternative but ride the same scratch transport: `mem0_value` is an
# 8-byte word and cannot back a 16-byte access.
SSE_MEMORY_ONLY_TOKENS = {
    "m128": 128,
    "m256": 256,
}

# Offset of an SSE memory operand within the 512-byte scratch window, so the
# 16-byte operand is centred and the fill either side stays observable.
SSE_OPERAND_OFFSET = 256

SSE_MEMORY_ADDRESS = TEST_MEMORY_ADDRESS + SSE_OPERAND_OFFSET

# x87 operands. `st` is always ST(0); `sti` is a non-zero logical slot, which
# resolves to a physical `x87_rN` field once TOP is fixed for the case.
# Every slot is swept: the register-operand forms encode the index in the
# opcode's low three bits, so a spec has a separate constructor per slot and a
# narrower sweep leaves most of them unreached.
X87_STI_INDICES = (1, 2, 3, 4, 5, 6, 7)

# TOP is hoisted to the case level rather than swept as a state field, so that
# every operand of one case resolves against the same physical rotation. 7 is
# included because it makes the physical file wrap.
X87_TOPS = (0, 3, 7)

# Tag-word classes swept per case. "full" exercises the ordinary path with
# every slot live; "empty" drives stack underflow, which is otherwise
# unreachable and is the half of the x87 exception model a full stack hides.
X87_TAG_CLASSES = ("full", "empty")

# Sentinel FIP/FDP/FOP seeds. Every non-control x87 instruction overwrites the
# instruction pointer and opcode, and memory forms overwrite the data pointer,
# so a result that still shows these values did not update them.
X87_SEEDED_IP = 0x1111_2222
X87_SEEDED_DP = 0x3333_4444
X87_SEEDED_OPCODE = 0x0111

# Mnemonics that decrement TOP before storing their result. The slot TOP moves
# into must be empty, or the push raises stack overflow before doing anything
# observable.
X87_PUSH_MNEMONICS = frozenset(
    {
        "FLD",
        "FLD1",
        "FLDZ",
        "FLDPI",
        "FLDL2E",
        "FLDL2T",
        "FLDLG2",
        "FLDLN2",
        "FILD",
        "FBLD",
        "FXTRACT",
        "FPTAN",
        "FSINCOS",
    }
)

# IEEE-754 bit patterns for typed floating memory operands, covering the same
# classes as the f80 pool: signed zeroes, unit values, denormals, infinities,
# quiet and signalling NaNs, and the largest finite magnitude.
F32_VALUES = (
    0x00000000,
    0x80000000,
    0x3F800000,
    0xBF800000,
    0x00000001,
    0x7F800000,
    0xFF800000,
    0x7FC00000,
    0x7F800001,
    0x7F7FFFFF,
)

F64_VALUES = (
    0x0000000000000000,
    0x8000000000000000,
    0x3FF0000000000000,
    0xBFF0000000000000,
    0x0000000000000001,
    0x7FF0000000000000,
    0xFFF0000000000000,
    0x7FF8000000000000,
    0x7FF0000000000001,
    0x7FEFFFFFFFFFFFFF,
)

# Typed x87 memory operands. Each maps to its assembler pointer prefix and the
# width of the value seeded at the memory word.
X87_MEMORY_TOKENS = {
    "m16cw": ("word ptr ", 16),
    "m16int": ("word ptr ", 16),
    "m32int": ("dword ptr ", 32),
    "m64int": ("qword ptr ", 64),
    "m32fp": ("dword ptr ", 32),
    "m64fp": ("qword ptr ", 64),
    "m80fp": ("tbyte ptr ", 80),
    "m80bcd": ("tbyte ptr ", 80),
}

# Environment and state images. These are addressed but never value-swept:
# the image is carried by `scratch_memory`, not by a single memory word.
X87_IMAGE_TOKENS = frozenset(
    {"m14byte", "m28byte", "m94byte", "m108byte", "m512byte"}
)

# Operands wider than the 64-bit `mem0_value` word, or that address a whole
# environment image, require the `scratch_memory` transport instead. They are
# recognised so they can be reported as skipped rather than silently truncated.
X87_SCRATCH_ONLY_TOKENS = frozenset({"m80fp", "m80bcd", *X87_IMAGE_TOKENS})

# Instructions that read a structured image out of memory. Their operand is a
# whole encoded FPU state, so it is built rather than swept; everything else
# with an image operand only writes one, and starts from plain fill.
X87_IMAGE_LOADERS = frozenset({"FXRSTOR", "FRSTOR", "FLDENV", "FBLD", "FLD"})


def _x87_image_values(token: str, op: str, top: int) -> tuple[str, ...]:
    """The `scratch_memory` images seeded for one image operand."""
    from generator import x87_images

    if op.upper() not in X87_IMAGE_LOADERS:
        # A store owns the structure it writes; the fill makes both what it
        # overwrote and what it left alone visible.
        return (x87_images.fill_image(),)
    if token == "m80bcd":
        return x87_images.bcd_images()
    if token == "m80fp":
        return tuple(x87_images.f80_image(value) for value in X87_F80_VALUES)
    if token == "m512byte":
        return tuple(x87_images.fxrstor_image(top, variant) for variant in (0, 1))
    # The legacy environment images differ only in whether the 80-bit payload
    # slots follow the 28-byte environment header.
    payloads = token in {"m94byte", "m108byte"}
    return tuple(
        x87_images.legacy_environment_image(top, variant, payloads=payloads)
        for variant in (0, 1)
    )


def _x87_image_variant(token: str, op: str, top: int) -> OperandVariant:
    return OperandVariant(
        asm=_memory_operand_text(token, f"[{MEMORY_BASE_REG}]"),
        varying_fields=(
            StateField("scratch_memory", _x87_image_values(token, op, top)),
        ),
        fixed_state={MEMORY_BASE_REG: TEST_MEMORY_ADDRESS},
        is_memory=True,
    )


def _x87_memory_values(token: str) -> tuple[int, ...]:
    """Value pool seeded at the memory word for a typed x87 operand."""
    if token == "m16cw":
        # FLDCW loads the rounding and precision controls; the curated words
        # are the ones that change how every later operation rounds.
        return X87_CONTROL_VALUES
    if token == "m32fp":
        return F32_VALUES
    if token == "m64fp":
        return F64_VALUES
    bits = X87_MEMORY_TOKENS[token][1]
    mask = _mask_for_bits(bits)
    return tuple(dict.fromkeys(value & mask for value in REG_VALUES))


# --- state field encoding ----------------------------------------------------
# Generated state values are always integers; a few fields are transported to
# the Aegis client as fixed-width hexadecimal strings instead. `value_to_x87`
# deliberately rejects numeric JSON, because a JSON number cannot retain every
# raw 80-bit encoding, so the conversion happens here at the boundary.
X87_REGISTER_FIELDS = frozenset(f"x87_r{index}" for index in range(8))

X87_REGISTER_BYTES = 10

# XMM state fields ride the same fixed-width hexadecimal transport: 32 digits
# of 16 little-endian bytes, the 128-bit analogue of `x87_rN`'s 20 digits.
XMM_REGISTER_FIELDS = frozenset(f"xmm{index}" for index in range(16))

XMM_REGISTER_BYTES = 16

YMM_REGISTER_FIELDS = frozenset(f"ymm{index}" for index in range(16))

YMM_REGISTER_BYTES = 32


def _encode_xmm_register(value: int) -> str:
    if not 0 <= value < (1 << 128):
        raise ValueError(f"xmm register value out of range: {value:#x}")
    return value.to_bytes(XMM_REGISTER_BYTES, "little").hex()


def _encode_ymm_register(value: int) -> str:
    if not 0 <= value < (1 << 256):
        raise ValueError(f"ymm register value out of range: {value:#x}")
    return value.to_bytes(YMM_REGISTER_BYTES, "little").hex()



def _encode_x87_register(value: int) -> str:
    if not 0 <= value < (1 << 80):
        raise ValueError(f"x87 register value out of range: {value:#x}")
    return value.to_bytes(X87_REGISTER_BYTES, "little").hex()


def _encode_state_value(name: str, value: int | str) -> int | str:
    """Renders one generated state value in its transport encoding."""
    if isinstance(value, str):
        # Already-encoded values (scratch memory images) pass through.
        return value
    if name in X87_REGISTER_FIELDS:
        return _encode_x87_register(value)
    if name in XMM_REGISTER_FIELDS:
        return _encode_xmm_register(value)
    if name in YMM_REGISTER_FIELDS:
        return _encode_ymm_register(value)
    if not 0 <= value <= MASK64:
        # Everything but `x87_rN`, `xmmN` and `ymmN` rides a 64-bit field. A wider value would
        # serialize as a JSON number the client decodes as a float, so catch
        # it here rather than at the hardware boundary.
        raise ValueError(
            f"state field {name!r} value {value:#x} exceeds its 64-bit transport"
        )
    return value


def _encode_state(state: dict[str, int | str]) -> dict[str, int | str]:
    return {name: _encode_state_value(name, value) for name, value in state.items()}


@dataclass(frozen=True)
class StateField:
    name: str
    # Image operands carry an already-encoded `scratch_memory` string; every
    # other field is an integer the serializer encodes.
    values: tuple[int, ...] | tuple[str, ...]


@dataclass(frozen=True)
class OperandVariant:
    asm: str
    varying_fields: tuple[StateField, ...] = ()
    fixed_state: dict[str, int | str] = field(default_factory=dict)
    is_memory: bool = False


@dataclass(frozen=True)
class ConcreteInstructionCase:
    operands: tuple[str, ...]
    varying_fields: tuple[StateField, ...]
    fixed_state: dict[str, int | str]


def _evex_to_vex(encoding: bytes, asm: str) -> bytes:
    """Rewrites an EVEX-encoded instruction as its VEX3 twin.

    Keystone prefers the AVX-512 encoding for a few VEX forms whose operands
    it cannot tell apart (VCVTS{S,D}2SI from memory, VEXTRACTPS to a
    register), which #UD on a host without AVX-512. The fields line up
    byte for byte once the EVEX-only ones are checked to be idle; the only
    incompatibility, disp8*N compression, cannot occur because the AVX
    memory operands carry a zero or a 32-bit displacement.
    """
    if len(encoding) < 4 or encoding[0] != 0x62:
        return encoding
    p0, p1, p2 = encoding[1], encoding[2], encoding[3]
    if p0 & 0x10 == 0 or p2 & 0x08 == 0 or p2 & 0x97 != 0 or p1 & 0x04 == 0:
        raise ValueError(f"EVEX encoding of {asm} has no VEX equivalent")
    mm = p0 & 0x03
    vex_l = 0x04 if p2 & 0x20 else 0
    rxb = p0 & 0xE0
    return bytes([0xC4, rxb | mm, (p1 & 0xF8) | vex_l | (p1 & 0x03), *encoding[4:]])


def _assemble_opcode_hex(assembler: Any, mnemonic: str, operands: list[str]) -> str:
    if not operands and mnemonic.upper() in STRING_OPCODES:
        return STRING_OPCODES[mnemonic.upper()]
    asm = _format_instruction(mnemonic, operands)
    encoding, _ = assembler.asm(asm, addr=FIRE_START_ADDRESS)
    if encoding is None:
        raise ValueError(f"failed to assemble: {asm}")
    encoding, _ = assembler.asm(asm, addr=FIRE_START_ADDRESS - len(encoding))
    return _evex_to_vex(bytes(encoding), asm).hex()


def _format_instruction(mnemonic: str, operands: list[str] | tuple[str, ...]) -> str:
    if operands:
        return f"{mnemonic.lower()} {', '.join(operands)}"
    return mnemonic.lower()


def _dedupe(values: list[int]) -> tuple[int, ...]:
    return tuple(OrderedDict.fromkeys(values))


def _mask_for_bits(bits: int) -> int:
    return (1 << bits) - 1


def _format_immediate(value: int, bits: int) -> str:
    sign_bit = 1 << (bits - 1)
    if value & sign_bit:
        value -= 1 << bits
    return hex(value)


def _parent_register(register_name: str) -> str:
    match register_name:
        case "al" | "ax" | "eax" | "rax":
            return "rax"
        case "bl" | "bx" | "ebx" | "rbx":
            return "rbx"
        case "cl" | "cx" | "ecx" | "rcx":
            return "rcx"
        case "dl" | "dx" | "edx" | "rdx":
            return "rdx"
        case _ if register_name.startswith("r"):
            if register_name.endswith(("b", "w", "d")):
                return register_name[:-1]
            return register_name
        case _:
            raise ValueError(f"unsupported register: {register_name}")


def _operand_bits(token: str) -> int | None:
    if token in FIXED_REGISTER_BITS:
        return FIXED_REGISTER_BITS[token]
    if _is_mmx_register(token):
        return 64
    if _is_xmm_register(token):
        return 128
    if _is_xmm_memory(token):
        return XMM_MEMORY_TOKENS[token]
    if _is_ymm_register(token):
        return 256
    if _is_ymm_memory(token):
        return YMM_MEMORY_TOKENS[token]
    if _is_x87_register(token):
        return 80
    if _is_x87_memory(token):
        return X87_MEMORY_TOKENS[token][1]
    if _is_x87_image(token):
        return None
    if token.startswith("imm") or token.startswith("rel"):
        return int(token[3:])
    if token.startswith("r/m"):
        return int(token[3:])
    if token.startswith("r") and token[1:].isdigit():
        return int(token[1:])
    if token == "m":
        return None
    if token.startswith("m") and token[1:].isdigit():
        return int(token[1:])
    return None


def _is_mmx_register(token: str) -> bool:
    return token == "mm"


def _is_xmm_register(token: str) -> bool:
    return token == "xmm"


def _is_xmm_memory(token: str) -> bool:
    """True for the combined `xmm/mN` register-or-memory tokens."""
    return token in XMM_MEMORY_TOKENS


def _is_ymm_register(token: str) -> bool:
    return token == "ymm"


def _is_ymm_memory(token: str) -> bool:
    return token in YMM_MEMORY_TOKENS


def _is_vector_register(token: str) -> bool:
    return _is_xmm_register(token) or _is_ymm_register(token)


def _is_vector_memory(token: str) -> bool:
    return _is_xmm_memory(token) or _is_ymm_memory(token)


def _is_x87_register(token: str) -> bool:
    return token in {"st", "sti"}


def _is_x87_memory(token: str) -> bool:
    return token in X87_MEMORY_TOKENS


def _is_x87_image(token: str) -> bool:
    return token in X87_IMAGE_TOKENS


def _supports_memory(token: str) -> bool:
    if _is_mmx_register(token) or _is_x87_register(token):
        return False
    if _is_vector_register(token):
        return False
    if _is_vector_memory(token):
        return True
    if _is_x87_memory(token) or _is_x87_image(token):
        return True
    return token == "m" or token.startswith("m") or token.startswith("r/m")


def _is_generic_register(token: str) -> bool:
    return token.startswith("r") and not token.startswith("r/m") and token[1:].isdigit()


def _is_fixed_register(token: str) -> bool:
    return token in FIXED_REGISTER_BITS


def _concrete_register(token: str, operand_index: int) -> str:
    bits = _operand_bits(token)
    if bits is None:
        raise ValueError(f"register width unavailable for {token}")
    registers = GENERIC_REGISTERS[bits]
    return registers[operand_index % len(registers)]


def _value_candidates(bits: int | None) -> tuple[int, ...]:
    if bits is None or bits >= 64:
        return tuple(REG_VALUES)
    mask = _mask_for_bits(bits)
    return _dedupe([value & mask for value in REG_VALUES])


def _immediate_values(bits: int) -> tuple[int, ...]:
    values = list(_value_candidates(bits))
    if len(values) <= 12:
        return tuple(values)
    sampled = values[:6] + values[-6:]
    return _dedupe(sampled)


def _many_operand_immediate_values(bits: int) -> tuple[int, ...]:
    mask = _mask_for_bits(bits)
    return _dedupe([value & mask for value in MANY_OPERAND_VALUES])


def _relative_values(bits: int) -> tuple[int, ...]:
    if bits == 8:
        return (0x10, 0x20, 0x40)
    return (0x100, 0x200, 0x4000)


def _memory_pointer_prefix(token: str) -> str:
    if _is_x87_memory(token):
        return X87_MEMORY_TOKENS[token][0]
    if _is_xmm_memory(token):
        return PTR_PREFIX[XMM_MEMORY_TOKENS[token]]
    if _is_ymm_memory(token):
        return PTR_PREFIX[YMM_MEMORY_TOKENS[token]]
    if _is_x87_image(token):
        return ""
    bits = _operand_bits(token)
    if bits is None:
        return ""
    return PTR_PREFIX.get(bits, "")


def _memory_operand_text(token: str, expression: str) -> str:
    return f"{_memory_pointer_prefix(token)}{expression}"


def _format_memory_displacement(displacement: int) -> str:
    if displacement < 0:
        return f"- {hex(abs(displacement))}"
    return f"+ {hex(displacement)}"


def _memory_value_field(memory_index: int, state_values: tuple[int, ...]) -> StateField:
    return StateField(f"mem{memory_index}_value", state_values)


def _memory_value_batches(state_values: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    batch_count = 1 + len(BASE_DISPLACEMENTS) + len(SIB_SCALES) * len(SIB_DISPLACEMENTS)
    batches: tuple[list[int], ...] = tuple([] for _ in range(batch_count))
    for index, value in enumerate(state_values):
        batches[index % batch_count].append(value)
    return tuple(
        tuple(batch) if batch else (state_values[index % len(state_values)],)
        for index, batch in enumerate(batches)
    )


def _base_register_value_for_displacement(
    displacement: int, target: int = TEST_MEMORY_ADDRESS
) -> int:
    return (target - displacement) & MASK64


def _sib_base_register_value(
    scale: int, displacement: int, target: int = TEST_MEMORY_ADDRESS
) -> int:
    return (target - MEMORY_INDEX_VALUE * scale - displacement) & MASK64


# BT/BTC/BTR/BTS with a memory destination and a *register* bit index address
# the byte at `base + (index s>> 3)`. The swept index pool reaches +-255, so the
# access ranges over 64 bytes either side of the operand - far outside the
# 8-byte `mem0_value` word. Seeding only that word made every such state diverge
# on memory the fixture never modelled, which the replay harness had to classify
# as a fixture limitation rather than a lifter result. These forms therefore use
# the 512-byte `scratch_memory` transport instead, with the operand placed at the
# centre of the window so the whole reachable range is seeded and compared.
BIT_INDEX_OPS = frozenset({"BT", "BTC", "BTR", "BTS"})

# Offset of the operand within the scratch window. The reachable range is
# +-(255 >> 3) = +-31 bytes around the operand, plus the operand's own 8 bytes.
BIT_INDEX_OPERAND_OFFSET = 256

BIT_INDEX_ADDRESS = TEST_MEMORY_ADDRESS + BIT_INDEX_OPERAND_OFFSET


def _bit_index_images() -> tuple[str, ...]:
    """Two complementary fills, so every bit position is tested set and clear."""
    from generator.x87_images import SCRATCH_MEMORY_SIZE

    return tuple(
        bytes([fill] * SCRATCH_MEMORY_SIZE).hex() for fill in (0xA5, 0x5A)
    )


# The reachable byte offset is `index s>> 3`, so the seeded window bounds the
# index: +-31 bytes is +-255 bits. Wider magnitudes from the general pool would
# address megabytes away and can never be modelled. Nothing is lost by dropping
# them - against a *register* destination the index is masked to the operand
# width, and the retained band already covers every masked residue.
BIT_INDEX_LIMIT = 255


def _bit_index_values(state_values: tuple[int, ...]) -> tuple[int, ...]:
    """The index pool for a bit-index instruction, bounded to the window."""
    return tuple(
        value
        for value in state_values
        if abs(value if value < (1 << 63) else value - (1 << 64))
        <= BIT_INDEX_LIMIT + 1
    )


def _is_bit_index_register(
    op: str, operand_tokens: list[str], operand_index: int
) -> bool:
    """True for the index operand of a bit-index instruction."""
    if op.upper() not in BIT_INDEX_OPS:
        return False
    return operand_index == 1 and len(operand_tokens) == 2


def _is_bit_index_memory_operand(
    op: str, operand_tokens: list[str], operand_index: int
) -> bool:
    """True for the destination of a bit-index instruction whose index is a
    register. An `imm8` index is masked to the operand width by the hardware, so
    it never leaves the operand and the plain `mem0_value` transport suffices."""
    if op.upper() not in BIT_INDEX_OPS:
        return False
    if operand_index != 0 or len(operand_tokens) != 2:
        return False
    return not operand_tokens[1].startswith("imm")


def _bit_index_memory_variants(token: str) -> list[OperandVariant]:
    """The addressing forms for a bit-index memory operand, scratch-backed."""
    images = _bit_index_images()
    variants = [
        OperandVariant(
            asm=_memory_operand_text(token, f"[{hex(BIT_INDEX_ADDRESS)}]"),
            varying_fields=(StateField("scratch_memory", images),),
            is_memory=True,
        )
    ]
    for displacement in BASE_DISPLACEMENTS:
        variants.append(
            OperandVariant(
                asm=_memory_operand_text(
                    token,
                    f"[{MEMORY_BASE_REG} {_format_memory_displacement(displacement)}]",
                ),
                varying_fields=(StateField("scratch_memory", images),),
                fixed_state={
                    MEMORY_BASE_REG: _base_register_value_for_displacement(
                        displacement, BIT_INDEX_ADDRESS
                    ),
                },
                is_memory=True,
            )
        )
    for scale in SIB_SCALES:
        for displacement in SIB_DISPLACEMENTS:
            variants.append(
                OperandVariant(
                    asm=_memory_operand_text(
                        token,
                        (
                            f"[{MEMORY_BASE_REG} + {MEMORY_INDEX_REG} * {scale} "
                            f"{_format_memory_displacement(displacement)}]"
                        ),
                    ),
                    varying_fields=(StateField("scratch_memory", images),),
                    fixed_state={
                        MEMORY_BASE_REG: _sib_base_register_value(
                            scale, displacement, BIT_INDEX_ADDRESS
                        ),
                        MEMORY_INDEX_REG: MEMORY_INDEX_VALUE,
                    },
                    is_memory=True,
                )
            )
    return variants


def _absolute_memory_variant(
    token: str, memory_index: int, state_values: tuple[int, ...]
) -> OperandVariant:
    return OperandVariant(
        asm=_memory_operand_text(token, f"[{hex(TEST_MEMORY_ADDRESS)}]"),
        varying_fields=(_memory_value_field(memory_index, state_values),),
        is_memory=True,
    )


def _base_memory_variant(
    token: str,
    memory_index: int,
    state_values: tuple[int, ...],
    displacement: int,
) -> OperandVariant:
    return OperandVariant(
        asm=_memory_operand_text(
            token,
            f"[{MEMORY_BASE_REG} {_format_memory_displacement(displacement)}]",
        ),
        varying_fields=(_memory_value_field(memory_index, state_values),),
        fixed_state={
            MEMORY_BASE_REG: _base_register_value_for_displacement(displacement),
        },
        is_memory=True,
    )


def _sib_memory_variant(
    token: str,
    memory_index: int,
    state_values: tuple[int, ...],
    scale: int,
    displacement: int,
) -> OperandVariant:
    return OperandVariant(
        asm=_memory_operand_text(
            token,
            (
                f"[{MEMORY_BASE_REG} + {MEMORY_INDEX_REG} * {scale} "
                f"{_format_memory_displacement(displacement)}]"
            ),
        ),
        varying_fields=(_memory_value_field(memory_index, state_values),),
        fixed_state={
            MEMORY_BASE_REG: _sib_base_register_value(scale, displacement),
            MEMORY_INDEX_REG: MEMORY_INDEX_VALUE,
        },
        is_memory=True,
    )


def _register_variant(
    token: str, operand_index: int, state_values: tuple[int, ...]
) -> OperandVariant:
    register_name = (
        token if _is_fixed_register(token) else _concrete_register(token, operand_index)
    )
    return OperandVariant(
        asm=register_name,
        varying_fields=(StateField(_parent_register(register_name), state_values),),
    )


def _mmx_variant(operand_index: int) -> OperandVariant:
    register = MMX_REGISTERS[operand_index % len(MMX_REGISTERS)]
    return OperandVariant(
        asm=register,
        varying_fields=(StateField(register, MMX_VALUES),),
    )


def _xmm_variant(operand_index: int) -> OperandVariant:
    register = XMM_REGISTERS[operand_index % len(XMM_REGISTERS)]
    return OperandVariant(
        asm=register,
        varying_fields=(StateField(register, XMM_VALUES),),
    )


def _avx_register_variant(token: str, operand_index: int, op: str) -> OperandVariant:
    """A VEX-encoded `xmm` or `ymm` operand, backed by its `ymmN` state field.

    The first operand of a VEX form is its write-only destination unless the
    instruction is one of the compares, so it is seeded rather than swept.
    """
    registers = YMM_REGISTERS if _is_ymm_register(token) else XMM_REGISTERS
    register = registers[operand_index % len(registers)]
    field = f"ymm{register[3:]}"
    if operand_index == 0 and op.upper() not in AVX_SOURCE_FIRST_OPERAND_OPS:
        values: tuple[int, ...] = (YMM_DEST_SEED,)
    elif AVX_MASK_OPERANDS.get(op.upper()) == operand_index:
        values = YMM_MASK_VALUES
    else:
        values = YMM_VALUES
    return OperandVariant(asm=register, varying_fields=(StateField(field, values),))


def _sse_memory_images(bits: int) -> tuple[str, ...]:
    """The `scratch_memory` windows seeded for one SSE memory operand.

    An SSE memory operand is up to 16 bytes wide, so it cannot ride the 8-byte
    `mem0_value` word. It goes through the same 512-byte transport the x87
    images and the bit-index window use, with the operand centred so the bytes
    either side stay filled and any overrun is visible in the result.
    """
    from generator.x87_images import SCRATCH_FILL, SCRATCH_MEMORY_SIZE

    width = bits // 8
    mask = (1 << bits) - 1
    pool = YMM_VALUES if bits > 128 else XMM_VALUES
    images: list[str] = []
    for value in dict.fromkeys(value & mask for value in pool):
        data = bytearray([SCRATCH_FILL] * SCRATCH_MEMORY_SIZE)
        data[SSE_OPERAND_OFFSET : SSE_OPERAND_OFFSET + width] = value.to_bytes(
            width, "little"
        )
        images.append(bytes(data).hex())
    return tuple(images)


def _sse_memory_variants(token: str) -> list[OperandVariant]:
    """Addressing forms for an SSE memory operand, scratch-backed.

    Only a representative set of addressing forms is emitted: as with the x87
    memory operands the value class matters far more than the address
    arithmetic here, and the full displacement matrix is already covered by
    the general-purpose corpus.
    """
    bits = (
        XMM_MEMORY_TOKENS.get(token)
        or YMM_MEMORY_TOKENS.get(token)
        or SSE_MEMORY_ONLY_TOKENS[token]
    )
    images = _sse_memory_images(bits)
    field = StateField("scratch_memory", images)
    return [
        OperandVariant(
            asm=_memory_operand_text(token, f"[{hex(SSE_MEMORY_ADDRESS)}]"),
            varying_fields=(field,),
            is_memory=True,
        ),
        OperandVariant(
            asm=_memory_operand_text(token, f"[{MEMORY_BASE_REG}]"),
            varying_fields=(field,),
            fixed_state={
                MEMORY_BASE_REG: _base_register_value_for_displacement(
                    0, SSE_MEMORY_ADDRESS
                )
            },
            is_memory=True,
        ),
        OperandVariant(
            asm=_memory_operand_text(
                token, f"[{MEMORY_BASE_REG} + {MEMORY_INDEX_REG} * 1 + 0x0]"
            ),
            varying_fields=(field,),
            fixed_state={
                MEMORY_BASE_REG: _sib_base_register_value(1, 0, SSE_MEMORY_ADDRESS),
                MEMORY_INDEX_REG: MEMORY_INDEX_VALUE,
            },
            is_memory=True,
        ),
    ]


def _xmm_memory_variants(token: str, operand_index: int) -> list[OperandVariant]:
    """`xmm/mN` expands to the register form plus the memory addressing forms,
    the way `r/mN` does."""
    return [_xmm_variant(operand_index), *_sse_memory_variants(token)]


def _avx_memory_variants(
    token: str, operand_index: int, op: str
) -> list[OperandVariant]:
    """`xmm/mN` and `ymm/m256` under VEX: the register form is backed by the
    256-bit state field and the memory forms ride the scratch window."""
    register_token = "ymm" if _is_ymm_memory(token) else "xmm"
    absolute, _base, sib = _sse_memory_variants(token)
    # Two addressing forms: the absolute one and the base+index one, which
    # exercises both VEX.B and VEX.X. The GPR corpus covers the rest.
    return [_avx_register_variant(register_token, operand_index, op), absolute, sib]


def _x87_variants(token: str, top: int) -> list[OperandVariant]:
    """Resolves a logical x87 operand against a TOP fixed for this case.

    TOP is hoisted to the case level by `_build_concrete_cases`, so within one
    variant the physical slot backing ST(i) is a constant and the operand maps
    to a static `x87_rN` state field.
    """
    indices = (0,) if token == "st" else X87_STI_INDICES
    variants = []
    for logical in indices:
        physical = (top + logical) & 7
        variants.append(
            OperandVariant(
                asm=f"st({logical})",
                varying_fields=(
                    StateField(f"x87_r{physical}", X87_F80_VALUES),
                ),
            )
        )
    return variants


def _operand_variants(
    token: str,
    operand_index: int,
    state_values: tuple[int, ...],
    memory_index: int | None = None,
    control_flow: bool = False,
    top: int = 0,
    op: str = "",
    bit_index_memory: bool = False,
    bit_index_register: bool = False,
    avx: bool = False,
) -> list[OperandVariant]:
    operand_state_values = CONTROL_FLOW_TARGET_VALUES if control_flow else state_values
    if bit_index_register:
        operand_state_values = _bit_index_values(operand_state_values)

    if _is_x87_image(token) or token in {"m80fp", "m80bcd"}:
        return [_x87_image_variant(token, op, top)]

    if _is_mmx_register(token):
        return [_mmx_variant(operand_index)]

    if avx and _is_vector_register(token):
        return [_avx_register_variant(token, operand_index, op)]

    if avx and _is_vector_memory(token):
        return _avx_memory_variants(token, operand_index, op)

    if _is_xmm_register(token):
        return [_xmm_variant(operand_index)]

    if _is_xmm_memory(token):
        return _xmm_memory_variants(token, operand_index)

    if _is_ymm_register(token) or _is_ymm_memory(token):
        raise ValueError(f"{token} operands need an AVX spec: {op}")

    if _is_x87_register(token):
        return _x87_variants(token, top)

    if _is_x87_memory(token):
        operand_state_values = _x87_memory_values(token)

    if op.upper() in {"LDMXCSR", "VLDMXCSR"}:
        # The word is loaded straight into MXCSR, whose bits 16-31 are
        # reserved and fault when set, so only the sweep values are legal.
        operand_state_values = MXCSR_VALUES

    if _is_fixed_register(token) or _is_generic_register(token):
        return [_register_variant(token, operand_index, operand_state_values)]

    if token.startswith("imm"):
        bits = _operand_bits(token)
        assert bits is not None
        if op.upper() in CMP_PREDICATE_OPS:
            return [
                OperandVariant(asm=_format_immediate(value, bits))
                for value in CMP_PREDICATE_VALUES
            ]
        if op.upper() in AVX_CMP_PREDICATE_OPS:
            return [
                OperandVariant(asm=_format_immediate(value, bits))
                for value in AVX_CMP_PREDICATE_VALUES
            ]
        values = (
            _many_operand_immediate_values(bits)
            if state_values == MANY_OPERAND_VALUES
            else _immediate_values(bits)
        )
        return [OperandVariant(asm=_format_immediate(value, bits)) for value in values]

    if token.startswith("rel"):
        bits = _operand_bits(token)
        assert bits is not None
        values = CONTROL_FLOW_TARGET_VALUES if control_flow else _relative_values(bits)
        return [OperandVariant(asm=hex(value)) for value in values]

    if token in SSE_MEMORY_ONLY_TOKENS:
        if memory_index is None:
            raise ValueError(f"memory index required for {token}")
        if avx:
            absolute, _base, sib = _sse_memory_variants(token)
            return [absolute, sib]
        return _sse_memory_variants(token)

    if _supports_memory(token):
        if memory_index is None:
            raise ValueError(f"memory index required for {token}")
        if bit_index_memory:
            register = _register_variant(
                f"r{token[3:]}", operand_index, operand_state_values
            )
            return [register, *_bit_index_memory_variants(token)]
        if _is_x87_memory(token) or op.upper() in {"LDMXCSR", "VLDMXCSR"}:
            # Every exceptional encoding must reach every addressing form: for
            # typed x87 memory (and the MXCSR word) the value class matters
            # more than the address arithmetic, so the pool is not
            # round-robined across variants. For the same reason only a
            # representative subset of addressing forms is emitted; the full
            # matrix is covered by the GPR corpus.
            return [
                _absolute_memory_variant(token, memory_index, operand_state_values),
                _base_memory_variant(token, memory_index, operand_state_values, 0),
                _sib_memory_variant(token, memory_index, operand_state_values, 1, 0),
            ]
        memory_batches = iter(_memory_value_batches(operand_state_values))
        variants = [
            _absolute_memory_variant(token, memory_index, next(memory_batches)),
        ]
        for displacement in BASE_DISPLACEMENTS:
            variants.append(
                _base_memory_variant(
                    token,
                    memory_index,
                    next(memory_batches),
                    displacement,
                )
            )
        for scale in SIB_SCALES:
            for displacement in SIB_DISPLACEMENTS:
                variants.append(
                    _sib_memory_variant(
                        token,
                        memory_index,
                        next(memory_batches),
                        scale,
                        displacement,
                    )
                )
        if token.startswith("r/m"):
            return [
                _register_variant(f"r{token[3:]}", operand_index, operand_state_values),
                *variants,
            ]
        return variants

    raise ValueError(f"unsupported operand token: {token}")


# State fields that carry their own curated value pool rather than being
# filled from the arity-derived register pool. `flag` established the pattern:
# the values are semantically chosen bit patterns, not magnitudes.
LOGICAL_FIELD_VALUES: dict[str, tuple[int, ...]] = {
    "x87_control": X87_CONTROL_VALUES,
    "x87_status": X87_STATUS_VALUES,
    "x87_tag": X87_TAG_VALUES,
    **{name: X87_F80_VALUES for name in sorted(X87_REGISTER_FIELDS)},
    **{f"mm{index}": MMX_VALUES for index in range(8)},
    **{name: XMM_VALUES for name in sorted(XMM_REGISTER_FIELDS)},
    **{name: YMM_VALUES for name in sorted(YMM_REGISTER_FIELDS)},
    "mxcsr": MXCSR_VALUES,
}

# Fields transported by name, which neither alias a GPR nor need width
# normalization.
NON_REGISTER_STATE_FIELDS = frozenset(
    {
        "x87_control",
        "x87_status",
        "x87_tag",
        "x87_top",
        "x87_opcode",
        "x87_ip",
        "x87_dp",
        *X87_REGISTER_FIELDS,
        *(f"mm{index}" for index in range(8)),
        *XMM_REGISTER_FIELDS,
        *YMM_REGISTER_FIELDS,
        "mxcsr",
    }
)


def _uses_x87_state(op: str, operand_tokens: list[str], value_pool: str) -> bool:
    return value_pool == "x87" or any(
        _is_x87_register(token) or _is_x87_memory(token) or _is_x87_image(token)
        for token in operand_tokens
    )


def _x87_case_fixed_state(
    op: str, top: int, tag_class: str, declared: frozenset[str] = frozenset()
) -> dict[str, int]:
    """The physical x87 file shared by every state of one concrete case.

    Every physical slot is seeded, so an instruction that reads a logical slot
    it was not given as an operand still reads a defined value, and one that
    writes a slot it should not touch is caught.
    """
    if tag_class == "empty":
        # Nothing is live, so every logical read is a stack underflow. The
        # payloads stay seeded: the abridged tag is what makes a slot empty,
        # and a lift that reads the register file anyway must still be caught.
        tag = 0x00
    else:
        tag = 0xFF
        if op.upper() in X87_PUSH_MNEMONICS:
            # TOP decrements on push, so the slot it lands in must read empty.
            tag &= ~(1 << ((top + 7) & 7)) & 0xFF
    # Seeding FIP/FDP/FOP costs no extra states - they are pinned, not swept -
    # but it is what makes them appear in the captured result at all, so an
    # instruction that fails to update them is finally observable.
    state: dict[str, int] = {
        "x87_tag": tag,
        "x87_ip": X87_SEEDED_IP,
        "x87_dp": X87_SEEDED_DP,
        "x87_opcode": X87_SEEDED_OPCODE,
    }
    if "x87_control" not in declared:
        # An instruction that declares the control word sweeps it instead: the
        # rounding and precision fields change what its result rounds to.
        state["x87_control"] = X87_CONTROL_RESET
    for physical in range(8):
        state[f"x87_r{physical}"] = X87_F80_VALUES[physical % len(X87_F80_VALUES)]
    return state


def _collapse_x87_register_sweeps(
    case: ConcreteInstructionCase,
) -> ConcreteInstructionCase:
    """Drops the operand-value sweep from a case that cannot read its operands.

    On the underflow path the result is determined by the empty tag, not by
    the payloads, so sweeping every f80 encoding would repeat one outcome.
    """
    fields = tuple(
        StateField(field.name, field.values[:1])
        if field.name in X87_REGISTER_FIELDS
        else field
        for field in case.varying_fields
    )
    return ConcreteInstructionCase(
        operands=case.operands,
        varying_fields=fields,
        fixed_state=case.fixed_state,
    )


def _x87_status_values(top: int) -> tuple[int, ...]:
    """Curated status words rebased onto this case's TOP.

    TOP is fixed per case so operands resolve statically, but the rest of the
    status word - the pending exception flags and the condition codes - still
    varies, which is the only input `FNSTSW` and friends actually read.
    """
    return tuple(
        dict.fromkeys(
            (value & ~(7 << 11)) | (top << 11) for value in X87_STATUS_VALUES
        )
    )


def _seeds_whole_mmx_file(operand_tokens: list[str], value_pool: str) -> bool:
    """Whether a form needs the MMX file populated without naming a register.

    EMMS takes no operands; what it does is reset the x87 tag word, so the
    file it acts on has to be populated and MMX-active first.
    """
    return value_pool == "mmx" and not any(
        _is_mmx_register(token) for token in operand_tokens
    )


def _mmx_file_fixed_state(seed: int) -> dict[str, int]:
    """All eight MMX registers at one value.

    They move together, as one case per seed: eight independently varying
    fields would be a Cartesian product of the pool with itself eight times.
    """
    return {f"mm{index}": seed for index in range(8)}


def _x87_implicit_slot_fields(operand_tokens: list[str], top: int) -> tuple[StateField, ...]:
    """Sweeps the logical slots an x87 form reads without naming them.

    The nullary mnemonics - FSQRT, FCHS, FPREM, FXCH and the rest - take both
    operands implicitly from the top of the stack. A memory form takes its
    second operand from memory, so only ST(0) is swept there; pairing the full
    register sweep with the memory pool multiplies out for no added coverage.
    """
    if any(_is_x87_register(token) for token in operand_tokens):
        return ()
    logical_slots = (
        (0,) if any(_supports_memory(token) for token in operand_tokens) else (0, 1)
    )
    return tuple(
        StateField(f"x87_r{(top + logical) & 7}", X87_F80_VALUES)
        for logical in logical_slots
    )


def _canonical_implicit_state_field(name: str) -> str:
    normalized = name.lower()
    if normalized in {"flag", "flags", "eflags", "rflags"}:
        return "flag"
    if normalized in NON_REGISTER_STATE_FIELDS:
        return normalized
    if normalized in XMM_REGISTER_FIELDS or normalized in YMM_REGISTER_FIELDS:
        return normalized
    return _parent_register(normalized)


def _effective_operand_count(
    operand_tokens: list[str],
    implicit_reads: list[str],
    implicit_writes: list[str],
    *,
    stack_memory: bool,
) -> int:
    implicit_fields = {
        _canonical_implicit_state_field(name)
        for name in [*implicit_reads, *implicit_writes]
    }
    return len(operand_tokens) + len(implicit_fields) + (1 if stack_memory else 0)


def _state_values_for_operand(count: int, value_pool: str) -> tuple[int, ...]:
    if value_pool == "mmx":
        return MMX_VALUES
    # The x87 pool is deliberately absent: f80 encodings are 80 bits wide and
    # belong only to the operands that hold them - `st`/`sti` and the typed
    # floating memory tokens - each of which selects the pool itself. Applying
    # it here would put an 80-bit value in a 16-bit memory word or a GPR.
    return _state_values_for_effective_operand_count(count)


def _state_values_for_effective_operand_count(count: int) -> tuple[int, ...]:
    if count > 3:
        return MANY_OPERAND_VALUES
    if count == 3:
        return THREE_OPERAND_REG_VALUES
    return tuple(REG_VALUES)


def _implicit_state_fields(
    implicit_reads: list[str],
    implicit_writes: list[str],
    *,
    stack_memory: bool,
    string_memory: bool,
    state_values: tuple[int, ...],
    flag_values: tuple[int, ...],
    pin_write_only_registers: bool = False,
) -> tuple[StateField, ...]:
    fields: OrderedDict[str, StateField] = OrderedDict()
    read_fields = {_canonical_implicit_state_field(n) for n in implicit_reads}
    for name in [*implicit_reads, *implicit_writes]:
        field_name = _canonical_implicit_state_field(name)
        write_only = field_name not in read_fields
        if field_name == "flag":
            # An instruction that overwrites every arithmetic flag without
            # reading any (the string compares) gets one seed, not the sweep.
            pinned = write_only and pin_write_only_registers
            fields[field_name] = StateField(
                field_name, flag_values[:1] if pinned else flag_values
            )
        elif field_name in XMM_REGISTER_FIELDS:
            # An implicit XMM input (the BLENDV mask) sweeps the whole pool; a
            # register the instruction only writes (PCMP{E,I}STRM's result)
            # is pinned, or it multiplies every case by the pool for nothing.
            fields[field_name] = StateField(
                field_name, XMM_VALUES[:1] if write_only else XMM_VALUES
            )
        elif field_name in YMM_REGISTER_FIELDS:
            # Same rule for the VEX forms; the write-only seed has a populated
            # upper half so VZERO* and VPCMP*STRM's zeroing is observable.
            fields[field_name] = StateField(
                field_name, (YMM_DEST_SEED,) if write_only else YMM_VALUES
            )
        elif field_name in LOGICAL_FIELD_VALUES:
            fields[field_name] = StateField(
                field_name, LOGICAL_FIELD_VALUES[field_name]
            )
        elif string_memory and field_name in {"rsi", "rdi"}:
            # String pointers are fixed to the two independently seeded words.
            continue
        elif stack_memory and field_name == "rsp":
            continue
        elif field_name == "rbp":
            continue
        elif write_only and pin_write_only_registers:
            fields[field_name] = StateField(field_name, state_values[:1])
        else:
            fields[field_name] = StateField(field_name, state_values)
    return tuple(fields.values())


# The x86 string mnemonics, matched exactly. A prefix test would also catch
# the SSE scalar forms - CMPSS, MOVSS, CMPSD/MOVSD's scalar meanings - and
# seed them with two string words and a pinned RSI/RDI they never touch.
STRING_MNEMONICS = frozenset(
    {
        *STRING_OPCODES,
        *(
            f"{stem}{size}"
            for stem in ("INS", "OUTS")
            for size in ("B", "W", "D")
        ),
    }
)


def _string_memory_fields(
    op: str, operand_tokens: Sequence[str] = ()
) -> tuple[str, ...]:
    """Returns the seeded words accessed by a non-REP x86 string operation.

    The string forms take no operands. CMPSD and MOVSD with operands are the
    scalar SSE2 instructions that happen to share the spelling; they read the
    operands they name, not RSI/RDI.
    """
    mnemonic = op.upper()
    if operand_tokens or mnemonic not in STRING_MNEMONICS:
        return ()
    if mnemonic.startswith(("CMPS", "MOVS")):
        return ("mem0_value", "mem1_value")
    if mnemonic.startswith(("LODS", "OUTS")):
        return ("mem0_value",)
    if mnemonic.startswith(("SCAS", "STOS", "INS")):
        return ("mem1_value",)
    return ()


def _scratch_fill_image() -> str:
    """The 512-byte window at its fill byte, with nothing seeded."""
    from generator.x87_images import SCRATCH_FILL, SCRATCH_MEMORY_SIZE

    return bytes([SCRATCH_FILL] * SCRATCH_MEMORY_SIZE).hex()


def _xlat_table_image() -> str:
    """A 512-byte table whose byte at offset `i` is `(37 * i + 11) & 0xff`."""
    from generator.x87_images import SCRATCH_MEMORY_SIZE

    return bytes((37 * i + 11) & 0xFF for i in range(SCRATCH_MEMORY_SIZE)).hex()


def _implicit_fixed_state(
    op: str,
    implicit_reads: list[str],
    implicit_writes: list[str],
    operand_tokens: Sequence[str] = (),
) -> dict[str, int | str]:
    fixed_state: dict[str, int | str] = {}
    if op.upper() == "XLATB":
        # The table lookup reads `[RBX + AL]`, up to 255 bytes past RBX, so the
        # whole 512-byte scratch window is seeded, with a distinct byte at every
        # offset so the loaded value identifies the offset that was read.
        fixed_state["rbx"] = TEST_MEMORY_ADDRESS
        fixed_state["scratch_memory"] = _xlat_table_image()
    if op.upper() in {"MASKMOVQ", "MASKMOVDQU", "VMASKMOVDQU"}:
        # The selected bytes are stored to [RDI]; sweeping it would fault
        # instead of exercising the mask. The window is seeded so the bytes
        # the mask leaves alone are observable next to the ones it writes.
        fixed_state["rdi"] = TEST_MEMORY_ADDRESS
        fixed_state["scratch_memory"] = _scratch_fill_image()
    string_memory_fields = _string_memory_fields(op, operand_tokens)
    if "mem0_value" in string_memory_fields:
        fixed_state["rsi"] = TEST_STRING_SOURCE_ADDRESS
    if "mem1_value" in string_memory_fields:
        fixed_state["rdi"] = TEST_STRING_DEST_ADDRESS
    for name in [*implicit_reads, *implicit_writes]:
        if _canonical_implicit_state_field(name) == "rbp":
            fixed_state["rbp"] = TEST_RBP
    return fixed_state


def _stack_memory_variant(
    memory_index: int, state_values: tuple[int, ...] = tuple(REG_VALUES)
) -> OperandVariant:
    return OperandVariant(
        asm="",
        varying_fields=(
            _memory_value_field(
                memory_index,
                state_values,
            ),
        ),
        fixed_state={
            "rsp": TEST_MEMORY_ADDRESS,
        },
        is_memory=True,
    )


def _stack_memory_values_for_instruction(
    op: str, *, stack_read: bool, control_flow: bool
) -> tuple[int, ...]:
    if stack_read and op.upper().startswith("POPF"):
        return tuple(FLAG_VALUES)
    if control_flow and stack_read:
        return CONTROL_FLOW_TARGET_VALUES
    return tuple(REG_VALUES)


def _field_for_instruction_operand(
    op: str, operand_index: int, field: StateField
) -> StateField:
    if op.upper() not in {"BSF", "BSR"} or operand_index != 1:
        return field

    values = tuple(value for value in field.values if value != 0)
    return StateField(field.name, values)


def _merge_state_field(
    field_map: OrderedDict[str, StateField], field: StateField
) -> None:
    existing = field_map.get(field.name)
    if existing is None or len(field.values) > len(existing.values):
        field_map[field.name] = field


def _merge_fixed_state(
    fixed_state: dict[str, int | str], additions: dict[str, int | str]
) -> None:
    for key, value in additions.items():
        prior = fixed_state.get(key)
        if prior is not None and prior != value:
            raise ValueError(f"conflicting fixed value for {key}: {prior} != {value}")
        fixed_state[key] = value


def _build_concrete_cases(
    op: str,
    operand_tokens: list[str],
    implicit_reads: list[str] | None = None,
    implicit_writes: list[str] | None = None,
    *,
    stack_read: bool = False,
    stack_write: bool = False,
    control_flow: bool = False,
    value_pool: str = "default",
    mxcsr: bool = False,
    avx: bool = False,
) -> list[ConcreteInstructionCase]:
    if _seeds_whole_mmx_file(operand_tokens, value_pool):
        seeded: list[ConcreteInstructionCase] = []
        for seed in MMX_LANE_VALUES:
            for case in _build_concrete_cases_for_top(
                op,
                operand_tokens,
                implicit_reads,
                implicit_writes,
                stack_read=stack_read,
                stack_write=stack_write,
                control_flow=control_flow,
                value_pool=value_pool,
                mxcsr=mxcsr,
                avx=avx,
            ):
                fixed = dict(case.fixed_state)
                _merge_fixed_state(fixed, _mmx_file_fixed_state(seed))
                seeded.append(
                    ConcreteInstructionCase(
                        operands=case.operands,
                        varying_fields=case.varying_fields,
                        fixed_state=fixed,
                    )
                )
        return seeded

    if _uses_x87_state(op, operand_tokens, value_pool):
        # TOP is fixed per case so every operand resolves against the same
        # physical rotation; one case is emitted per swept TOP.
        cases: list[ConcreteInstructionCase] = []
        for top in X87_TOPS:
            for tag_class in X87_TAG_CLASSES:
                built = _build_concrete_cases_for_top(
                    op,
                    operand_tokens,
                    implicit_reads,
                    implicit_writes,
                    stack_read=stack_read,
                    stack_write=stack_write,
                    control_flow=control_flow,
                    value_pool=value_pool,
                    top=top,
                    tag_class=tag_class,
                    mxcsr=mxcsr,
                    avx=avx,
                )
                if tag_class == "empty":
                    built = [_collapse_x87_register_sweeps(c) for c in built]
                cases.extend(built)
        return cases
    return _build_concrete_cases_for_top(
        op,
        operand_tokens,
        implicit_reads,
        implicit_writes,
        stack_read=stack_read,
        stack_write=stack_write,
        control_flow=control_flow,
        value_pool=value_pool,
        top=0,
        mxcsr=mxcsr,
        avx=avx,
    )


def _build_concrete_cases_for_top(
    op: str,
    operand_tokens: list[str],
    implicit_reads: list[str] | None = None,
    implicit_writes: list[str] | None = None,
    *,
    stack_read: bool = False,
    stack_write: bool = False,
    control_flow: bool = False,
    value_pool: str = "default",
    top: int = 0,
    tag_class: str = "full",
    mxcsr: bool = False,
    avx: bool = False,
) -> list[ConcreteInstructionCase]:
    variant_groups: list[list[OperandVariant]] = []
    stack_memory = stack_read or stack_write
    effective_operand_count = _effective_operand_count(
        operand_tokens,
        implicit_reads or [],
        implicit_writes or [],
        stack_memory=stack_memory,
    )
    state_values = _state_values_for_operand(effective_operand_count, value_pool)
    explicit_memory_count = 0
    for operand_index, token in enumerate(operand_tokens):
        current_memory_index = explicit_memory_count if _supports_memory(token) else None
        if current_memory_index is not None:
            explicit_memory_count += 1
        variant_groups.append(
            _operand_variants(
                token,
                operand_index,
                state_values,
                memory_index=current_memory_index,
                control_flow=control_flow,
                top=top,
                op=op,
                bit_index_memory=(
                    current_memory_index is not None
                    and _is_bit_index_memory_operand(op, operand_tokens, operand_index)
                ),
                bit_index_register=_is_bit_index_register(
                    op, operand_tokens, operand_index
                ),
                avx=avx,
            )
        )

    extra_variants: tuple[OperandVariant, ...] = ()
    if stack_memory:
        stack_state_values = _stack_memory_values_for_instruction(
            op,
            stack_read=stack_read,
            control_flow=control_flow,
        )
        extra_variants = (_stack_memory_variant(0, stack_state_values),)

    if explicit_memory_count >= 2:
        print(f"Too many memory operands, for {op} {operand_tokens}")
        return []

    string_memory_fields = _string_memory_fields(op, operand_tokens)
    if avx:
        # A VEX form that names an implicit XMM register writes all 256 bits
        # of it, so its state field is the YMM one.
        implicit_reads = [_avx_implicit_field(name) for name in implicit_reads or ()]
        implicit_writes = [_avx_implicit_field(name) for name in implicit_writes or ()]
    implicit_fields = _implicit_state_fields(
        implicit_reads or (),
        implicit_writes or (),
        stack_memory=stack_memory,
        string_memory=bool(string_memory_fields),
        state_values=state_values,
        flag_values=STRING_FLAG_VALUES if string_memory_fields else tuple(FLAG_VALUES),
        pin_write_only_registers=op.upper() in WHOLE_REGISTER_WRITE_OPS,
    )

    seen_operands: set[tuple[str, ...]] = set()
    concrete_cases: list[ConcreteInstructionCase] = []
    for chosen_variants in itertools.product(*variant_groups):
        memory_count = sum(
            variant.is_memory for variant in (*chosen_variants, *extra_variants)
        )

        if memory_count > 1:
            continue

        operands = tuple(variant.asm for variant in chosen_variants)
        if operands in seen_operands:
            continue
        seen_operands.add(operands)

        field_map: OrderedDict[str, StateField] = OrderedDict()
        fixed_state = _implicit_fixed_state(
            op,
            implicit_reads or (),
            implicit_writes or (),
            operand_tokens,
        )
        if _uses_x87_state(op, operand_tokens, value_pool):
            declared = frozenset(
                _canonical_implicit_state_field(name)
                for name in [*(implicit_reads or ()), *(implicit_writes or ())]
            )
            _merge_fixed_state(
                fixed_state, _x87_case_fixed_state(op, top, tag_class, declared)
            )

        for operand_index, variant in enumerate(chosen_variants):
            for field in variant.varying_fields:
                field = _field_for_instruction_operand(op, operand_index, field)
                _merge_state_field(field_map, field)
            _merge_fixed_state(fixed_state, variant.fixed_state)

        for variant in extra_variants:
            for field in variant.varying_fields:
                _merge_state_field(field_map, field)
            _merge_fixed_state(fixed_state, variant.fixed_state)

        if _uses_x87_state(op, operand_tokens, value_pool):
            _merge_state_field(
                field_map, StateField("x87_status", _x87_status_values(top))
            )
            for slot_field in _x87_implicit_slot_fields(operand_tokens, top):
                _merge_state_field(field_map, slot_field)

        for field in implicit_fields:
            if field.name in fixed_state:
                continue
            _merge_state_field(field_map, field)

        if mxcsr:
            # Only floating-point SSE forms sweep MXCSR: the rounding mode and
            # the FTZ/DAZ controls change what they compute. Integer SSE never
            # reads it, so the key stays absent there and the client applies
            # its own default rather than multiplying the corpus by six.
            mxcsr_values = (
                (MXCSR_DEFAULT, MXCSR_DAZ)
                if op.upper() in AVX_COMPARE_MXCSR_OPS
                else MXCSR_VALUES
            )
            _merge_state_field(field_map, StateField("mxcsr", mxcsr_values))

        for memory_field in string_memory_fields:
            _merge_state_field(
                field_map, StateField(memory_field, STRING_MEMORY_VALUES)
            )

        concrete_cases.append(
            ConcreteInstructionCase(
                operands=operands,
                varying_fields=tuple(field_map.values()),
                fixed_state=fixed_state,
            )
        )

    return concrete_cases


def _build_initial_states(
    case: ConcreteInstructionCase, progress: tqdm | None = None
) -> list[dict[str, int | str]]:
    state_fields = list(case.varying_fields)

    states: list[dict[str, int | str]] = []
    for values in itertools.product(*(field.values for field in state_fields)):
        state = dict(case.fixed_state)
        for field, value in zip(state_fields, values, strict=True):
            state[field.name] = value
        states.append(_encode_state(state))
        if progress is not None:
            progress.update(1)
    return states


def _state_count_for_case(case: ConcreteInstructionCase) -> int:
    count = 1
    for field in case.varying_fields:
        count *= len(field.values)
    return count


def _avx_implicit_field(name: str) -> str:
    normalized = name.lower()
    if normalized in XMM_REGISTER_FIELDS:
        return f"ymm{normalized[3:]}"
    return name


def _has_unsupported_implicit_memory_access(
    op: str, implicit_reads: list[str], implicit_writes: list[str]
) -> bool:
    # Port-string instructions require I/O-port state, which is deliberately
    # separate from the ordinary two-word memory model used by MOVS/CMPS/etc.
    return op.upper() in STRING_MNEMONICS and op.upper().startswith(("INS", "OUTS"))


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from db import append_test_case_states, clear_db, create_schema
    from db import existing_test_case_instructions, insert_instruction
    from db import insert_test_case, open_db
    from keystone import KS_ARCH_X86, KS_MODE_64, Ks
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description="Generate the Binit corpus.")
    parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "keep the existing corpus and its results, and only insert the "
            "test cases whose instruction text is not in the database yet"
        ),
    )
    options = parser.parse_args(argv)

    source_file = Path(__file__).resolve().parent / "data" / "insn.json"

    db = parse_instruction_json(source_file, expand_templates=True)

    assembler = Ks(KS_ARCH_X86, KS_MODE_64)

    con = open_db()
    create_schema(con)

    existing_instructions: set[str] = set()
    if options.append:
        existing_instructions = existing_test_case_instructions(con)
    else:
        answer = input("This will delete all existing data. Type 'yes' to continue: ")
        if answer.strip() != "yes":
            print("Aborted.")
            return 0
        clear_db(con)

    instruction_ids: dict[str, int] = {}
    for spec in sorted(db.instructions.values(), key=lambda spec: spec.name):
        instruction_ids[spec.name] = insert_instruction(
            con,
            spec.name,
            spec.url,
            spec.undefined_flags,
            tags=["control_flow"] if spec.control_flow else None,
        )
    con.commit()

    concrete_cases_by_form: dict[
        tuple[str, tuple[str, ...]], list[ConcreteInstructionCase]
    ] = {}
    total_states = 0
    counted_test_cases: set[tuple[str, tuple[str, ...]]] = set()
    for instruction_name in sorted(db.instructions):
        spec = db.instructions[instruction_name]
        if _has_unsupported_implicit_memory_access(
            spec.name, spec.implicit_reads, spec.implicit_writes
        ):
            continue
        for operands in spec.args:
            cases = _build_concrete_cases(
                spec.name,
                operands,
                implicit_reads=spec.implicit_reads,
                implicit_writes=spec.implicit_writes,
                stack_read=spec.stack_read,
                stack_write=spec.stack_write,
                control_flow=spec.control_flow,
                value_pool=spec.value_pool,
                mxcsr=spec.mxcsr,
                avx=spec.avx,
            )
            concrete_cases_by_form[(instruction_name, tuple(operands))] = cases
            for case in cases:
                counted_test_cases.add((spec.name, case.operands))
                total_states += _state_count_for_case(case)

    skipped: list[tuple[str, list[str], str]] = []
    generated = 0
    inserted_test_cases: set[tuple[str, tuple[str, ...]]] = set()

    with tqdm(
        total=total_states, desc="Generating initial states", unit="state"
    ) as pbar:
        for instruction_name in sorted(db.instructions):
            spec = db.instructions[instruction_name]

            if _has_unsupported_implicit_memory_access(
                spec.name, spec.implicit_reads, spec.implicit_writes
            ):
                continue

            for operands in spec.args:
                concrete_cases = concrete_cases_by_form[
                    (instruction_name, tuple(operands))
                ]
                # Several concrete cases can share one operand spelling: an
                # x87 form emits one per TOP rotation and tag class. They are
                # the same instruction, so their states merge into the single
                # row `test_cases.instruction` allows rather than displacing
                # one another.
                for case in concrete_cases:
                    test_key = (spec.name, case.operands)
                    concrete_operands = list(case.operands)
                    if (
                        _format_instruction(spec.name, concrete_operands)
                        in existing_instructions
                    ):
                        pbar.update(_state_count_for_case(case))
                        continue
                    try:
                        opcode_hex = _assemble_opcode_hex(
                            assembler, spec.name, concrete_operands
                        )
                    except Exception as exc:
                        skipped.append((spec.name, concrete_operands, str(exc)))
                        pbar.update(_state_count_for_case(case))
                        continue

                    initial_states = _build_initial_states(case, pbar)
                    if test_key in inserted_test_cases:
                        append_test_case_states(
                            con,
                            _format_instruction(spec.name, concrete_operands),
                            initial_states,
                        )
                    else:
                        inserted_test_cases.add(test_key)
                        insert_test_case(
                            con,
                            _format_instruction(spec.name, concrete_operands),
                            opcode_hex,
                            instruction_ids[spec.name],
                            initial_states,
                        )
                    con.commit()
                    generated += len(initial_states)

    print(
        f"Inserted {generated} initial states across test cases from {len(db.instructions)} instructions."
    )
    if skipped:
        print(f"skipped {len(skipped)} unassemblable instruction/operand pairs")

    # Generation succeeding is not the same as the corpus being worth running:
    # a declared field can end up pinned to one value, which no exit status
    # reports. Cross-check the stored states against the model before the
    # hardware replay spends hours on them.
    from generator.validate_corpus import validate

    problems = validate(con, db.instructions)
    if problems:
        print(f"corpus validation FAILED: {len(problems)} problems")
        for problem in problems[:20]:
            print(f"  {problem}")
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
        return 1
    print("corpus validation OK: every declared state field varies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
