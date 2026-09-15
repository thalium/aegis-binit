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


def test_sti_resolves_against_the_case_top() -> None:
    # TOP is fixed per case, so ST(i) maps to a static physical slot.
    variants = m._operand_variants("sti", 1, (), top=3)
    assert [v.asm for v in variants] == [f"st({i})" for i in range(1, 8)]
    assert [v.varying_fields[0].name for v in variants] == [
        f"x87_r{(3 + i) & 7}" for i in range(1, 8)
    ]
    # And the physical file wraps at TOP=7.
    (variant,) = m._operand_variants("st", 0, (), top=7)
    assert variant.varying_fields[0].name == "x87_r7"
    variants = m._operand_variants("sti", 1, (), top=7)
    assert [v.varying_fields[0].name for v in variants] == [
        f"x87_r{(7 + i) & 7}" for i in range(1, 8)
    ]


def test_every_st_slot_is_swept() -> None:
    """The register forms encode the slot in the opcode, so each slot is its
    own constructor: sweeping a subset leaves the rest of them unreached."""
    assert m.X87_STI_INDICES == (1, 2, 3, 4, 5, 6, 7)


def test_every_operand_of_a_case_shares_one_top() -> None:
    cases = m._build_concrete_cases("FADD", ["st", "sti"], value_pool="x87")
    assert len(cases) == (
        len(m.X87_TOPS) * len(m.X87_TAG_CLASSES) * len(m.X87_STI_INDICES)
    )
    for case in cases:
        status = next(f for f in case.varying_fields if f.name == "x87_status")
        tops = {(value >> 11) & 7 for value in status.values}
        assert len(tops) == 1  # one rotation per case, whatever else varies
        (top,) = tops
        slots = {f.name for f in case.varying_fields if f.name.startswith("x87_r")}
        assert f"x87_r{top}" in slots  # ST(0) is always the case's TOP slot


def test_push_mnemonics_leave_the_landing_slot_empty() -> None:
    # A push onto a full stack raises overflow before doing anything else.
    assert m._x87_case_fixed_state("FLD", 0, "full")["x87_tag"] == 0x7F
    assert m._x87_case_fixed_state("FADD", 0, "full")["x87_tag"] == 0xFF


def test_mm_token_is_not_treated_as_a_memory_operand() -> None:
    # `_supports_memory` matches any token starting with "m".
    assert not m._supports_memory("mm")
    assert m._supports_memory("m32int")
    assert m._supports_memory("m64")


def test_typed_x87_memory_uses_its_own_value_pool() -> None:
    assert m._x87_memory_values("m32fp") == m.F32_VALUES
    assert m._x87_memory_values("m64fp") == m.F64_VALUES
    integer_pool = m._x87_memory_values("m16int")
    assert all(value <= 0xFFFF for value in integer_pool)


def test_every_addressing_form_sees_every_exceptional_encoding() -> None:
    cases = m._build_concrete_cases("FLD", ["m32fp"], value_pool="x87")
    by_operand: dict[tuple[str, ...], set[int]] = {}
    for case in cases:
        seen = by_operand.setdefault(case.operands, set())
        for state in m._build_initial_states(case):
            seen.add(state["mem0_value"])
    for operands, seen in by_operand.items():
        assert seen == set(m.F32_VALUES), operands


def test_emms_seeds_the_whole_mmx_file_without_a_cartesian_product() -> None:
    cases = m._build_concrete_cases("EMMS", [], value_pool="mmx")
    assert len(cases) == len(m.MMX_LANE_VALUES)
    for case in cases:
        seeds = {case.fixed_state[f"mm{index}"] for index in range(8)}
        assert len(seeds) == 1  # all eight registers move together
    seeded = {case.fixed_state["mm0"] for case in cases}
    assert seeded == set(m.MMX_LANE_VALUES)


def test_underflow_class_empties_the_tag_word_but_keeps_the_payloads() -> None:
    state = m._x87_case_fixed_state("FADD", 0, "empty")
    assert state["x87_tag"] == 0x00
    # A lift that reads the register file regardless of the tag must still be
    # caught, so the payloads stay seeded.
    assert all(f"x87_r{index}" in state for index in range(8))


def test_every_x87_form_reaches_both_tag_classes() -> None:
    for form in (["st", "sti"], ["sti"], [], ["m32fp"]):
        cases = m._build_concrete_cases("FADD", form, value_pool="x87")
        tags = {case.fixed_state["x87_tag"] for case in cases}
        assert 0x00 in tags, form  # stack underflow is reachable
        assert tags - {0x00}, form  # and so is the ordinary full-stack path


def test_underflow_cases_do_not_repeat_one_outcome_across_the_f80_pool() -> None:
    cases = m._build_concrete_cases("FSQRT", [], value_pool="x87")
    empty = [c for c in cases if c.fixed_state["x87_tag"] == 0x00]
    full = [c for c in cases if c.fixed_state["x87_tag"] != 0x00]
    assert empty and full
    for case in empty:
        for field in case.varying_fields:
            if field.name in m.X87_REGISTER_FIELDS:
                assert len(field.values) == 1
    # The ordinary path still sweeps every encoding.
    swept = max(
        len(f.values)
        for c in full
        for f in c.varying_fields
        if f.name in m.X87_REGISTER_FIELDS
    )
    assert swept == len(m.X87_F80_VALUES)


def test_values_wider_than_the_transport_are_rejected() -> None:
    # An 80-bit value in a 64-bit field serializes as a JSON number that the
    # Aegis client decodes as a float and refuses.
    with pytest.raises(ValueError):
        m._encode_state_value("mem0_value", m.X87_POS_ONE)


def test_x87_forms_never_put_an_f80_value_in_a_narrow_operand() -> None:
    from generator.insn_parser import parse_instruction_json

    db = parse_instruction_json("generator/data/insn.json")
    for name, spec in sorted(db.instructions.items()):
        if spec.value_pool != "x87":
            continue
        for form in spec.args:
            for case in m._build_concrete_cases(
                name,
                form,
                spec.implicit_reads,
                spec.implicit_writes,
                value_pool=spec.value_pool,
            ):
                for field in case.varying_fields:
                    if field.name in m.X87_REGISTER_FIELDS:
                        continue
                    # Image operands carry an encoded string, not a scalar.
                    numeric = [v for v in field.values if isinstance(v, int)]
                    if not numeric:
                        continue
                    assert max(numeric) <= m.MASK64, (name, form, field.name)


def test_declaring_the_control_word_sweeps_it_instead_of_pinning_it() -> None:
    pinned = m._build_concrete_cases("FXCH", [], value_pool="x87")
    assert all(c.fixed_state["x87_control"] == m.X87_CONTROL_RESET for c in pinned)

    swept = m._build_concrete_cases("FDIV", ["st", "sti"], ["x87_control"], [],
                                    value_pool="x87")
    for case in swept:
        assert "x87_control" not in case.fixed_state
        field = next(f for f in case.varying_fields if f.name == "x87_control")
        assert field.values == m.X87_CONTROL_VALUES


def test_rounding_sensitive_instructions_declare_the_control_word() -> None:
    from generator.insn_parser import parse_instruction_json

    db = parse_instruction_json("generator/data/insn.json")
    # Rounding and precision control change what these results round to; a
    # single pinned control word would never exercise that.
    for name in ("FADD", "FDIV", "FMUL", "FSQRT", "FRNDINT", "FIST", "FSTP"):
        assert "x87_control" in db.instructions[name].implicit_reads, name


def _decode_xmm(encoded: str) -> int:
    """Mirrors the Aegis client's little-endian decoding of an `xmmN` field."""
    assert len(encoded) == 32
    return int.from_bytes(bytes.fromhex(encoded), "little")


def test_xmm_registers_ride_a_128_bit_hex_transport() -> None:
    # The 64-bit guard below must not reject them: an XMM value cannot be a
    # JSON number, so it takes the same fixed-width string route as x87_rN.
    for value in m.XMM_VALUES:
        assert _decode_xmm(m._encode_state_value("xmm0", value)) == value


def test_ordinary_fields_still_refuse_a_value_wider_than_their_transport() -> None:
    with pytest.raises(ValueError):
        m._encode_state_value("mm0", 1 << 64)
    with pytest.raises(ValueError):
        m._encode_state_value("mxcsr", 1 << 64)
