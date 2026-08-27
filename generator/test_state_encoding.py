"""Groundwork for x87/MMX: transport encoding and curated value pools."""
from __future__ import annotations

import pytest

from generator import make_test_cases as m
from generator.insn_parser import ParseError, _validate_value_pool


def test_mmx_pool_exercises_lane_boundaries() -> None:
    # A packed-byte saturation bug is only observable when a lane sits on its
    # own signed limit, which the previous f80-derived values never did.
    assert 0x7F7F7F7F7F7F7F7F in m.MMX_VALUES
    assert 0x8080808080808080 in m.MMX_VALUES
    for value in m.MMX_VALUES:
        assert 0 <= value <= m.MASK64
    assert len(set(m.MMX_VALUES)) == len(m.MMX_VALUES)


def test_mmx_pool_extends_rather_than_replaces_the_general_magnitudes() -> None:
    # Widening the pool must never drop coverage the GPR sweep already had.
    assert set(m.REG_VALUES) <= set(m.MMX_VALUES)
    assert set(m.MMX_LANE_VALUES) <= set(m.MMX_VALUES)


def test_x87_pool_covers_the_exceptional_classes() -> None:
    for value in (
        m.X87_POS_ZERO,
        m.X87_NEG_ZERO,
        m.X87_DENORMAL,
        m.X87_POS_INF,
        m.X87_NEG_INF,
        m.X87_QUIET_NAN,
        m.X87_SIGNALING_NAN,
        m.X87_INDEFINITE,
    ):
        assert value in m.X87_F80_VALUES
    assert len(set(m.X87_F80_VALUES)) == len(m.X87_F80_VALUES)
    for value in m.X87_F80_VALUES:
        assert 0 <= value < (1 << 80)


def test_x87_control_pool_spans_rounding_and_precision() -> None:
    rounding = {value & 0x0C00 for value in m.X87_CONTROL_VALUES}
    precision = {value & 0x0300 for value in m.X87_CONTROL_VALUES}
    assert rounding == {0x0000, 0x0400, 0x0800, 0x0C00}
    assert precision == {0x0000, 0x0200, 0x0300}


def test_x87_status_pool_presets_the_condition_codes() -> None:
    # A lift that fails to overwrite C0..C3 must not pass on a zeroed field.
    assert any(value & 0x4700 for value in m.X87_STATUS_VALUES)
    assert {(value >> 11) & 7 for value in m.X87_STATUS_VALUES} >= {0, 1, 3, 7}

def _decode(encoded: str) -> int:
    """Mirrors the Aegis client's `value_to_x87` little-endian decoding."""
    assert len(encoded) == 20
    return int.from_bytes(bytes.fromhex(encoded), "little")


@pytest.mark.parametrize("value", m.X87_F80_VALUES)
def test_x87_registers_round_trip_through_the_transport_encoding(value: int) -> None:
    encoded = m._encode_state_value("x87_r0", value)
    assert isinstance(encoded, str)
    assert len(encoded) == 20
    assert encoded == encoded.lower()
    assert _decode(encoded) == value


def test_x87_encoding_matches_the_corpus_representation() -> None:
    # Values already present in the shipped corpus, as produced by the
    # hand-written admit scripts this groundwork replaces.
    assert m._encode_state_value("x87_r0", m.X87_POS_ONE) == "0000000000000080ff3f"
    assert m._encode_state_value("x87_r0", m.X87_NEG_INF) == "0000000000000080ffff"
    assert m._encode_state_value("x87_r0", m.X87_QUIET_NAN) == "00000000000000c0ff7f"


def test_out_of_range_x87_values_are_rejected() -> None:
    with pytest.raises(ValueError):
        m._encode_state_value("x87_r0", 1 << 80)


def test_non_x87_fields_stay_numeric() -> None:
    # `mm` registers are ordinary 64-bit values on the wire, unlike `x87_rN`.
    assert m._encode_state_value("mm0", m.MMX_VALUES[3]) == m.MMX_VALUES[3]
    assert m._encode_state_value("rax", 0x1234) == 0x1234


def test_encoding_is_applied_to_every_generated_state() -> None:
    case = m.ConcreteInstructionCase(
        operands=("st0",),
        varying_fields=(m.StateField("x87_r0", m.X87_F80_VALUES),),
        fixed_state={"x87_r1": m.X87_POS_ZERO, "rax": 7},
    )
    states = m._build_initial_states(case)
    assert len(states) == len(m.X87_F80_VALUES)
    for state in states:
        assert isinstance(state["x87_r0"], str)
        assert isinstance(state["x87_r1"], str)  # fixed state is encoded too
        assert state["rax"] == 7


def test_general_purpose_generation_is_unchanged() -> None:
    # Byte-identical to the shipped `add rax, rbx` corpus row.
    cases = m._build_concrete_cases("ADD", ["r64", "r64"], ["flag"], ["flag"])
    case = next(c for c in cases if c.operands == ("rax", "rbx"))
    states = m._build_initial_states(case)
    assert len(states) == 2592
    assert states[0] == {"rax": 0, "rbx": 0, "flag": 0}


def test_x87_control_and_status_use_curated_pools_not_register_magnitudes() -> None:
    fields = {
        f.name: f
        for f in m._implicit_state_fields(
            ["x87_control"],
            ["x87_status", "x87_tag"],
            stack_memory=False,
            string_memory=False,
            state_values=tuple(m.REG_VALUES),
            flag_values=tuple(m.FLAG_VALUES),
        )
    }
    assert fields["x87_control"].values == m.X87_CONTROL_VALUES
    assert fields["x87_status"].values == m.X87_STATUS_VALUES
    assert fields["x87_tag"].values == m.X87_TAG_VALUES


def test_x87_pointer_fields_fall_through_to_the_general_pool() -> None:
    # FIP/FDP are address magnitudes, not bit-fields, so they are not curated.
    (field,) = m._implicit_state_fields(
        ["x87_ip"],
        [],
        stack_memory=False,
        string_memory=False,
        state_values=tuple(m.REG_VALUES),
        flag_values=tuple(m.FLAG_VALUES),
    )
    assert field.values == tuple(m.REG_VALUES)


def test_x87_and_mmx_field_names_survive_canonicalization() -> None:
    for name in ["x87_control", "x87_r0", "x87_ip", "x87_opcode", "mm0", "mm7"]:
        assert m._canonical_implicit_state_field(name) == name
    # GPR aliasing is unaffected.
    assert m._canonical_implicit_state_field("eax") == "rax"
    assert m._canonical_implicit_state_field("eflags") == "flag"


def test_value_pool_validation() -> None:
    assert _validate_value_pool(None, "$.X.value_pool") == "default"
    assert _validate_value_pool("mmx", "$.X.value_pool") == "mmx"
    with pytest.raises(ParseError):
        _validate_value_pool("sse", "$.X.value_pool")
