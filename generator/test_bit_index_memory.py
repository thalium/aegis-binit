"""BT/BTC/BTR/BTS memory forms with a register bit index.

The index is not masked to the operand width, so the access ranges tens of
bytes either side of the operand. These cases therefore have to be seeded
through the 512-byte `scratch_memory` transport rather than the 8-byte
`mem0_value` word; anything outside the seeded window is memory the replay
harness cannot compare.
"""
from __future__ import annotations

import pytest

from generator import make_test_cases as m
from generator.x87_images import SCRATCH_MEMORY_SIZE


def _displacement(asm: str) -> int:
    """The signed displacement out of a rendered `[...]` operand."""
    inner = asm[asm.index("[") + 1 : asm.index("]")]
    tail = inner.rsplit("*", 1)[-1] if "*" in inner else inner
    sign, _, literal = tail.rpartition(" ")
    if not sign.endswith(("+", "-")):
        return 0
    value = int(literal, 16)
    return -value if sign.endswith("-") else value


def _variants(op: str, tokens: list[str]) -> list[m.OperandVariant]:
    return m._operand_variants(
        tokens[0],
        0,
        m._state_values_for_operand(2, "default"),
        memory_index=0,
        op=op,
        bit_index_memory=m._is_bit_index_memory_operand(op, tokens, 0),
    )


@pytest.mark.parametrize("op", sorted(m.BIT_INDEX_OPS))
def test_register_index_forms_use_the_scratch_transport(op: str) -> None:
    memory = [v for v in _variants(op, ["r/m64", "r64"]) if v.is_memory]
    assert memory
    for variant in memory:
        fields = {field.name for field in variant.varying_fields}
        assert fields == {"scratch_memory"}


@pytest.mark.parametrize("op", sorted(m.BIT_INDEX_OPS))
def test_immediate_index_forms_keep_the_word_transport(op: str) -> None:
    """An `imm8` index is masked to the operand width, so it never leaves it."""
    memory = [v for v in _variants(op, ["r/m64", "imm8"]) if v.is_memory]
    assert memory
    for variant in memory:
        fields = {field.name for field in variant.varying_fields}
        assert fields == {"mem0_value"}


def test_other_instructions_are_untouched() -> None:
    memory = [v for v in _variants("ADD", ["r/m64", "r64"]) if v.is_memory]
    assert memory
    for variant in memory:
        assert {f.name for f in variant.varying_fields} == {"mem0_value"}


def test_every_reachable_byte_lies_inside_the_seeded_window() -> None:
    """The swept index pool reaches +-255 bits, i.e. +-31 bytes, and the widest
    operand covers 8 more. All of it must fall inside the 512-byte window."""
    indices = [
        value if value < (1 << 63) else value - (1 << 64)
        for value in m._bit_index_values(m._state_values_for_operand(2, "default"))
    ]
    assert max(indices) == 255 and min(indices) == -256
    for index in indices:
        first = m.BIT_INDEX_OPERAND_OFFSET + (index >> 3)
        assert 0 <= first and first + 8 <= SCRATCH_MEMORY_SIZE


def test_the_two_fills_are_complementary() -> None:
    """Each bit position must be reachable both set and clear, or BT's CF
    result is only ever observed one way round."""
    first, second = (bytes.fromhex(image) for image in m._bit_index_images())
    assert len(first) == len(second) == SCRATCH_MEMORY_SIZE
    assert all(a ^ b == 0xFF for a, b in zip(first, second))


@pytest.mark.parametrize("op", sorted(m.BIT_INDEX_OPS))
def test_addressing_forms_all_centre_the_operand(op: str) -> None:
    """Whatever the addressing arithmetic, the effective address is the same."""
    for variant in _variants(op, ["r/m64", "r64"]):
        if not variant.is_memory:
            continue
        state = variant.fixed_state or {}
        base = state.get(m.MEMORY_BASE_REG)
        if base is None:
            assert hex(m.BIT_INDEX_ADDRESS) in variant.asm
            continue
        index = state.get(m.MEMORY_INDEX_REG, 0)
        effective = (base + index + _displacement(variant.asm)) & m.MASK64
        assert effective == m.BIT_INDEX_ADDRESS


def test_the_index_pool_is_bounded_to_the_window() -> None:
    """The general pool reaches 4294967295, which addresses 512MB from the
    operand. Such an index cannot be modelled by any window, so it is dropped."""
    general = m._state_values_for_operand(2, "default")
    bounded = m._bit_index_values(general)
    assert set(bounded) < set(general)
    assert all(
        abs(value if value < (1 << 63) else value - (1 << 64)) <= 256
        for value in bounded
    )


def test_the_bounded_pool_still_covers_every_masked_residue() -> None:
    """Against a register destination the index is masked to the operand width,
    so dropping the wide magnitudes must not lose a reachable bit position."""
    general = m._state_values_for_operand(2, "default")
    bounded = m._bit_index_values(general)
    for width in (16, 32, 64):
        assert {value % width for value in general} == {
            value % width for value in bounded
        }
