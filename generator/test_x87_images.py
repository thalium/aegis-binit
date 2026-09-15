"""The environment instructions read and write structured memory images."""
from __future__ import annotations

import pytest

from generator import make_test_cases as m
from generator import x87_images


def _decode(image: str) -> bytes:
    assert len(image) == x87_images.SCRATCH_MEMORY_SIZE * 2
    return bytes.fromhex(image)


@pytest.mark.parametrize(
    "token,op",
    [
        ("m512byte", "FXRSTOR"),
        ("m108byte", "FRSTOR"),
        ("m28byte", "FLDENV"),
        ("m80bcd", "FBLD"),
        ("m80fp", "FLD"),
    ],
)
def test_loaders_receive_a_built_image(token: str, op: str) -> None:
    values = m._x87_image_values(token, op, top=0)
    assert len(values) > 1  # more than one image, so the operand actually varies
    for image in values:
        data = _decode(image)
        assert len(data) == x87_images.SCRATCH_MEMORY_SIZE
        # A built image is not pure fill; something was written into it.
        assert set(data) != {x87_images.SCRATCH_FILL}


@pytest.mark.parametrize("op", ["FXSAVE", "FNSAVE", "FNSTENV", "FBSTP", "FSTP"])
def test_stores_start_from_recognisable_fill(op: str) -> None:
    token = {"FXSAVE": "m512byte", "FNSAVE": "m108byte", "FNSTENV": "m28byte",
             "FBSTP": "m80bcd", "FSTP": "m80fp"}[op]
    (image,) = m._x87_image_values(token, op, top=0)
    # The store owns the structure it writes; starting from fill makes both
    # what it overwrote and what it left alone visible in the result.
    assert set(_decode(image)) == {x87_images.SCRATCH_FILL}


def test_bcd_encodes_packed_decimal_little_endian() -> None:
    data = _decode(x87_images.bcd_image(1234567890))
    assert data[:5] == bytes([0x90, 0x78, 0x56, 0x34, 0x12])
    assert data[9] == 0x00  # sign byte, positive
    assert _decode(x87_images.bcd_image(1, negative=True))[9] == 0x80


def test_bcd_pool_covers_both_signs_and_the_format_limit() -> None:
    images = x87_images.bcd_images()
    assert len(images) == len(x87_images.BCD_VALUES) * 2
    assert len({*images}) == len(images)
    largest = _decode(x87_images.bcd_image(999_999_999_999_999_999))
    assert largest[:9] == bytes([0x99] * 9)


def test_fxrstor_image_carries_the_environment_fields() -> None:
    data = _decode(x87_images.fxrstor_image(top=3, variant=1))
    status = int.from_bytes(data[2:4], "little")
    assert (status >> 11) & 7 == 3  # TOP is encoded in the image, not the CPU
    assert int.from_bytes(data[8:16], "little") != 0  # FIP
    assert int.from_bytes(data[16:24], "little") != 0  # FDP


def test_image_operands_pin_the_base_register() -> None:
    cases = m._build_concrete_cases("FXRSTOR", ["m512byte"], value_pool="x87")
    for case in cases:
        assert case.fixed_state[m.MEMORY_BASE_REG] == m.TEST_MEMORY_ADDRESS


def test_x87_cases_seed_the_instruction_and_data_pointers() -> None:
    # Seeding is what makes FIP/FDP/FOP appear in the captured result, so an
    # instruction that fails to update them becomes observable.
    state = m._build_initial_states(
        m._build_concrete_cases("FSQRT", [], value_pool="x87")[0]
    )[0]
    assert state["x87_ip"] == m.X87_SEEDED_IP
    assert state["x87_dp"] == m.X87_SEEDED_DP
    assert state["x87_opcode"] == m.X87_SEEDED_OPCODE
