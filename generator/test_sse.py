"""SSE/SSE2 groundwork: the `xmm` operand token, its pools, and MXCSR.

The 128-bit register file is the first state wider than the `x87_rN`
transport, and the first memory operand wider than the eight-byte
`mem0_value` word that is not a structured image. These checks pin both.
"""
from __future__ import annotations

import pytest

from generator import make_test_cases as m
from generator.insn_parser import parse_instruction_json
from generator.x87_images import SCRATCH_FILL, SCRATCH_MEMORY_SIZE

DB = parse_instruction_json("generator/data/insn.json", expand_templates=True)


# --- value pool --------------------------------------------------------------


def test_pool_is_128_bit_and_deduplicated() -> None:
    assert len(set(m.XMM_VALUES)) == len(m.XMM_VALUES)
    for value in m.XMM_VALUES:
        assert 0 <= value <= m.MASK128


def test_pool_size_stays_in_budget() -> None:
    # The pool multiplies against itself for a two-operand form, so growth
    # here is quadratic in the corpus. 30-40 is the agreed band.
    assert 30 <= len(m.XMM_VALUES) <= 40


def test_every_mmx_lane_pattern_is_present_doubled() -> None:
    for value in m.MMX_LANE_VALUES:
        assert (value | (value << 64)) in m.XMM_VALUES


def test_pool_has_asymmetric_halves() -> None:
    """A lift that swaps or fuses the two quadwords is only caught by a value
    whose halves differ."""
    asymmetric = [
        value
        for value in m.XMM_VALUES
        if (value & m.MASK64) != (value >> 64)
    ]
    assert asymmetric
    assert 0x0102040810204080 in m.XMM_VALUES
    assert (0x0102040810204080 << 64) in m.XMM_VALUES


@pytest.mark.parametrize("special", m.SSE_F32_SPECIALS)
def test_every_f32_class_appears_in_all_four_lanes(special: int) -> None:
    assert m._f32x4((special,) * 4) in m.XMM_VALUES


@pytest.mark.parametrize("special", m.SSE_F64_SPECIALS)
def test_every_f64_class_appears_in_both_lanes(special: int) -> None:
    assert m._f64x2((special,) * 2) in m.XMM_VALUES


def test_float_specials_cover_the_exceptional_classes() -> None:
    for value in (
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
    ):
        assert value in m.SSE_F32_SPECIALS
    assert len(m.SSE_F64_SPECIALS) == len(m.SSE_F32_SPECIALS)


def test_mixed_lane_vectors_have_distinct_lanes() -> None:
    for value in m.XMM_MIXED_VALUES:
        assert value in m.XMM_VALUES
    lanes = [(m.XMM_MIXED_VALUES[0] >> (32 * i)) & 0xFFFFFFFF for i in range(4)]
    assert len(set(lanes)) == 4


# --- transport encoding ------------------------------------------------------


def _decode(encoded: str) -> int:
    """Mirrors the Aegis client's little-endian decoding of an xmm field."""
    assert len(encoded) == 32
    return int.from_bytes(bytes.fromhex(encoded), "little")


@pytest.mark.parametrize("index", range(16))
def test_every_xmm_register_encodes_as_32_hex_digits(index: int) -> None:
    name = f"xmm{index}"
    assert name in m.XMM_REGISTER_FIELDS
    for value in m.XMM_VALUES:
        encoded = m._encode_state_value(name, value)
        assert isinstance(encoded, str)
        assert encoded == encoded.lower()
        assert _decode(encoded) == value


def test_encoding_is_little_endian() -> None:
    assert m._encode_state_value("xmm0", 1) == "01" + "00" * 15
    assert m._encode_state_value("xmm0", 1 << 120) == "00" * 15 + "01"


def test_out_of_range_xmm_value_is_rejected() -> None:
    with pytest.raises(ValueError):
        m._encode_state_value("xmm0", 1 << 128)


def test_a_wide_value_in_an_ordinary_field_is_still_rejected() -> None:
    with pytest.raises(ValueError):
        m._encode_state_value("rax", 1 << 64)


def test_xmm_fields_are_registered_as_transported_by_name() -> None:
    for index in range(16):
        assert f"xmm{index}" in m.NON_REGISTER_STATE_FIELDS
        assert m.LOGICAL_FIELD_VALUES[f"xmm{index}"] == m.XMM_VALUES
        assert m._canonical_implicit_state_field(f"xmm{index}") == f"xmm{index}"


def test_mxcsr_is_registered_and_16_bit() -> None:
    assert "mxcsr" in m.NON_REGISTER_STATE_FIELDS
    assert m.LOGICAL_FIELD_VALUES["mxcsr"] == m.MXCSR_VALUES
    for value in m.MXCSR_VALUES:
        assert 0 <= value <= 0xFFFF
        assert m._encode_state_value("mxcsr", value) == value


def test_mxcsr_sweep_covers_every_rounding_mode_and_ftz_daz() -> None:
    assert {value & 0x6000 for value in m.MXCSR_VALUES} == {
        0x0000,
        0x2000,
        0x4000,
        0x6000,
    }
    assert any(value & 0x8000 for value in m.MXCSR_VALUES)  # FTZ
    assert any(value & 0x0040 for value in m.MXCSR_VALUES)  # DAZ
    # Every exception stays masked, so no case raises #XM.
    for value in m.MXCSR_VALUES:
        assert value & 0x1F80 == 0x1F80 or value & 0x1F80 in {0x1F80, 0x1F80}
    assert m.MXCSR_DEFAULT == 0x1F80


# --- operand token -----------------------------------------------------------


def test_xmm_token_picks_a_register_per_operand_index() -> None:
    assert m._is_xmm_register("xmm")
    assert m._operand_bits("xmm") == 128
    assert not m._supports_memory("xmm")
    for index, expected in enumerate(m.XMM_REGISTERS):
        variant = m._xmm_variant(index)
        assert variant.asm == expected
        assert not variant.is_memory
        assert variant.varying_fields == (m.StateField(expected, m.XMM_VALUES),)


def test_two_operand_form_reads_and_writes_different_registers() -> None:
    cases = m._build_concrete_cases("PADDB", ["xmm", "xmm"])
    assert [c.operands for c in cases] == [("xmm1", "xmm2")]
    assert {f.name for f in cases[0].varying_fields} == {"xmm1", "xmm2"}


@pytest.mark.parametrize("token,bits", sorted(m.XMM_MEMORY_TOKENS.items()))
def test_combined_token_splits_into_register_and_memory(token: str, bits: int) -> None:
    variants = m._operand_variants(token, 1, (), memory_index=0)
    assert variants[0].asm == "xmm2"
    memory = variants[1:]
    assert memory
    for variant in memory:
        assert variant.is_memory
        # Wider than `mem0_value`, so the whole operand rides the window.
        assert {f.name for f in variant.varying_fields} == {"scratch_memory"}
        assert variant.asm.startswith(m.PTR_PREFIX[bits])


def test_memory_operand_is_centred_in_the_scratch_window() -> None:
    images = m._sse_memory_images(128)
    assert len(images) == len(set(images))
    for image in images:
        data = bytes.fromhex(image)
        assert len(data) == SCRATCH_MEMORY_SIZE
        # Fill either side, so an overrun is visible in the captured result.
        assert data[: m.SSE_OPERAND_OFFSET] == bytes(
            [SCRATCH_FILL] * m.SSE_OPERAND_OFFSET
        )
        assert data[m.SSE_OPERAND_OFFSET + 16 :] == bytes(
            [SCRATCH_FILL] * (SCRATCH_MEMORY_SIZE - m.SSE_OPERAND_OFFSET - 16)
        )
    seeded = {
        int.from_bytes(
            bytes.fromhex(image)[m.SSE_OPERAND_OFFSET : m.SSE_OPERAND_OFFSET + 16],
            "little",
        )
        for image in images
    }
    assert seeded == set(m.XMM_VALUES)


@pytest.mark.parametrize("bits", (32, 64))
def test_narrow_memory_operands_truncate_the_same_pool(bits: int) -> None:
    mask = (1 << bits) - 1
    width = bits // 8
    seeded = {
        int.from_bytes(
            bytes.fromhex(image)[m.SSE_OPERAND_OFFSET : m.SSE_OPERAND_OFFSET + width],
            "little",
        )
        for image in m._sse_memory_images(bits)
    }
    assert seeded == {value & mask for value in m.XMM_VALUES}


def test_memory_forms_address_the_centred_operand() -> None:
    assert m.SSE_MEMORY_ADDRESS == m.TEST_MEMORY_ADDRESS + m.SSE_OPERAND_OFFSET
    # 16-byte aligned, or every MOVAPS/MOVAPD case would fault.
    assert m.SSE_MEMORY_ADDRESS % 16 == 0
    for variant in m._sse_memory_variants("xmm/m128"):
        base = variant.fixed_state.get(m.MEMORY_BASE_REG)
        if base is None:
            assert hex(m.SSE_MEMORY_ADDRESS) in variant.asm
            continue
        index = variant.fixed_state.get(m.MEMORY_INDEX_REG, 0)
        assert (base + index) & m.MASK64 == m.SSE_MEMORY_ADDRESS


def test_a_case_never_pairs_two_memory_operands() -> None:
    for case in m._build_concrete_cases("PADDB", ["xmm", "xmm/m128"]):
        assert sum("ptr" in operand for operand in case.operands) <= 1


# --- MXCSR sweep marker ------------------------------------------------------


def _fields(op: str, form: list[str], mxcsr: bool) -> set[str]:
    names: set[str] = set()
    for case in m._build_concrete_cases(op, form, mxcsr=mxcsr):
        names |= {f.name for f in case.varying_fields}
    return names


def test_float_forms_sweep_mxcsr() -> None:
    assert "mxcsr" in _fields("ADDPS", ["xmm", "xmm/m128"], True)
    for case in m._build_concrete_cases("ADDPS", ["xmm", "xmm/m128"], mxcsr=True):
        field = next(f for f in case.varying_fields if f.name == "mxcsr")
        assert field.values == m.MXCSR_VALUES


def test_integer_forms_omit_the_key_entirely() -> None:
    """Absent, not pinned: the client defaults it, and the corpus is not
    multiplied by six for an instruction that never reads it."""
    assert "mxcsr" not in _fields("PADDB", ["xmm", "xmm/m128"], False)
    for case in m._build_concrete_cases("PADDB", ["xmm", "xmm/m128"]):
        assert "mxcsr" not in case.fixed_state


def test_the_marker_is_explicit_metadata_not_a_mnemonic_guess() -> None:
    assert DB.instructions["ADDPS"].mxcsr
    assert DB.instructions["ADDSD"].mxcsr
    assert DB.instructions["CVTSI2SS"].mxcsr
    assert not DB.instructions["PADDB"].mxcsr
    assert not DB.instructions["PXOR"].mxcsr
    # A logical operation on float data still does not read MXCSR.
    assert not DB.instructions["XORPS"].mxcsr


def test_compare_predicates_are_restricted_to_the_defined_encodings() -> None:
    for op in sorted(m.CMP_PREDICATE_OPS):
        variants = m._operand_variants("imm8", 2, (), op=op)
        assert [v.asm for v in variants] == [hex(value) for value in range(8)]


def test_string_mnemonics_are_matched_exactly() -> None:
    # CMPSS and MOVSS are SSE scalars, not string operations; a prefix match
    # seeded them with two string words and a pinned RSI/RDI.
    assert m._string_memory_fields("CMPSS") == ()
    assert m._string_memory_fields("MOVSS") == ()
    assert m._string_memory_fields("CMPSB") == ("mem0_value", "mem1_value")
    assert m._string_memory_fields("STOSQ") == ("mem1_value",)


# --- metadata ----------------------------------------------------------------

SCALAR_SS = [
    "ADDSS", "SUBSS", "MULSS", "DIVSS", "SQRTSS", "MINSS", "MAXSS",
    "COMISS", "UCOMISS", "CMPSS", "MOVSS", "CVTSS2SD",
]
SCALAR_SD = [
    "ADDSD", "SUBSD", "MULSD", "DIVSD", "SQRTSD", "MINSD", "MAXSD",
    "COMISD", "UCOMISD", "CVTSD2SS",
]
PACKED_FLOAT = [
    "ADDPS", "ADDPD", "SUBPS", "SUBPD", "MULPS", "MULPD", "DIVPS", "DIVPD",
    "SQRTPS", "SQRTPD", "MINPS", "MINPD", "MAXPS", "MAXPD", "CMPPS", "CMPPD",
    "SHUFPS", "SHUFPD", "UNPCKHPS", "UNPCKLPS", "UNPCKHPD", "UNPCKLPD",
    "MOVAPS", "MOVUPS", "MOVAPD", "MOVUPD", "CVTDQ2PS", "CVTPS2DQ",
    "CVTTPS2DQ", "CVTPD2DQ", "CVTTPD2DQ", "CVTPD2PS",
]
PACKED_INTEGER = [
    "PADDB", "PADDW", "PADDD", "PADDQ", "PSUBB", "PSUBW", "PSUBD", "PSUBQ",
    "PCMPEQB", "PCMPEQW", "PCMPEQD", "PCMPGTB", "PCMPGTW", "PCMPGTD",
    "PAND", "PANDN", "POR", "PXOR", "PUNPCKLBW", "PUNPCKHBW",
    "PACKSSWB", "PACKUSWB", "PMULLW", "PMULHW", "PAVGB", "PMADDWD",
    "PSADBW", "MOVDQA", "MOVDQU",
]
SHIFTS = ["PSLLW", "PSLLD", "PSLLQ", "PSRLW", "PSRLD", "PSRLQ", "PSRAW", "PSRAD"]


@pytest.mark.parametrize("name", PACKED_INTEGER + PACKED_FLOAT + SHIFTS)
def test_packed_forms_take_a_128_bit_register_or_memory_source(name: str) -> None:
    forms = [tuple(form) for form in DB.instructions[name].args]
    assert any("xmm/m128" in form for form in forms), forms


@pytest.mark.parametrize("name", SHIFTS)
def test_shifts_also_take_an_immediate_count(name: str) -> None:
    assert ["xmm", "imm8"] in DB.instructions[name].args


@pytest.mark.parametrize("name", ["PSHUFD", "PSHUFHW", "PSHUFLW"])
def test_shuffles_take_an_immediate_selector(name: str) -> None:
    assert DB.instructions[name].args == [["xmm", "xmm/m128", "imm8"]]


@pytest.mark.parametrize("name", SCALAR_SS)
def test_single_precision_scalars_take_a_32_bit_source(name: str) -> None:
    assert DB.instructions[name].args[0][1] == "xmm/m32"


@pytest.mark.parametrize("name", SCALAR_SD)
def test_double_precision_scalars_take_a_64_bit_source(name: str) -> None:
    assert DB.instructions[name].args[0][1] == "xmm/m64"


@pytest.mark.parametrize("name", SCALAR_SS + SCALAR_SD + PACKED_FLOAT)
def test_every_float_form_declares_the_mxcsr_sweep(name: str) -> None:
    spec = DB.instructions[name]
    if name in {"SHUFPS", "SHUFPD", "UNPCKHPS", "UNPCKLPS", "UNPCKHPD",
                "UNPCKLPD", "MOVAPS", "MOVUPS", "MOVAPD", "MOVUPD"}:
        # Data movement and lane selection: no arithmetic, no rounding.
        assert not spec.mxcsr
        return
    assert spec.mxcsr, name


@pytest.mark.parametrize("name", PACKED_INTEGER + SHIFTS)
def test_integer_forms_do_not_declare_it(name: str) -> None:
    assert not DB.instructions[name].mxcsr, name


@pytest.mark.parametrize(
    "name", ["COMISS", "COMISD", "UCOMISS", "UCOMISD"]
)
def test_comparisons_that_report_in_eflags_declare_it(name: str) -> None:
    assert "flag" in DB.instructions[name].implicit_writes


@pytest.mark.parametrize(
    "name,forms",
    [
        ("CVTSI2SS", [["xmm", "r/m32"], ["xmm", "r/m64"]]),
        ("CVTSI2SD", [["xmm", "r/m32"], ["xmm", "r/m64"]]),
        ("CVTSS2SI", [["r32", "xmm/m32"], ["r64", "xmm/m32"]]),
        ("CVTTSS2SI", [["r32", "xmm/m32"], ["r64", "xmm/m32"]]),
        ("CVTSD2SI", [["r32", "xmm/m64"], ["r64", "xmm/m64"]]),
        ("CVTTSD2SI", [["r32", "xmm/m64"], ["r64", "xmm/m64"]]),
    ],
)
def test_conversions_cross_the_register_files_in_both_widths(
    name: str, forms: list[list[str]]
) -> None:
    assert DB.instructions[name].args == forms


def test_every_sse_entry_has_a_reference_url() -> None:
    for name, spec in sorted(DB.instructions.items()):
        if not any("xmm" in token for form in spec.args for token in form):
            continue
        assert spec.url.startswith("https://www.felixcloutier.com/x86/"), name


# --- end to end --------------------------------------------------------------

SAMPLES = [
    ("PADDB", ["xmm", "xmm/m128"], False),
    ("PSHUFD", ["xmm", "xmm/m128", "imm8"], False),
    ("PSLLW", ["xmm", "imm8"], False),
    ("ADDSS", ["xmm", "xmm/m32"], True),
    ("ADDSD", ["xmm", "xmm/m64"], True),
    ("CMPPS", ["xmm", "xmm/m128", "imm8"], True),
    ("CVTSI2SD", ["xmm", "r/m64"], True),
    ("CVTTSS2SI", ["r32", "xmm/m32"], True),
    ("MOVAPS", ["xmm", "xmm/m128"], False),
]


@pytest.fixture(scope="module")
def assembler():
    keystone = pytest.importorskip("keystone")
    return keystone.Ks(keystone.KS_ARCH_X86, keystone.KS_MODE_64)


@pytest.mark.parametrize("name,form,mxcsr", SAMPLES)
def test_concrete_cases_assemble_and_encode(
    assembler, name: str, form: list[str], mxcsr: bool
) -> None:
    spec = DB.instructions[name]
    cases = m._build_concrete_cases(
        name, form, implicit_writes=spec.implicit_writes, mxcsr=mxcsr
    )
    assert cases
    for case in cases:
        opcode = m._assemble_opcode_hex(assembler, name, list(case.operands))
        assert opcode and len(opcode) % 2 == 0
        # One state per case is enough: the encoding is per field, not per
        # combination, and the full product is millions of states.
        probe = m.ConcreteInstructionCase(
            operands=case.operands,
            varying_fields=tuple(
                m.StateField(f.name, f.values[-1:]) for f in case.varying_fields
            ),
            fixed_state=case.fixed_state,
        )
        state = m._build_initial_states(probe)[0]
        for key, value in state.items():
            if key in m.XMM_REGISTER_FIELDS:
                assert isinstance(value, str) and len(value) == 32
            elif key == "scratch_memory":
                assert isinstance(value, str) and len(value) == 2 * SCRATCH_MEMORY_SIZE
            elif key == "mxcsr":
                assert value in m.MXCSR_VALUES
        assert ("mxcsr" in state) == mxcsr


# --- implicit xmm0 -----------------------------------------------------------


def test_explicit_operands_never_land_on_the_implicit_xmm0() -> None:
    assert "xmm0" not in m.XMM_REGISTERS


def test_implicit_xmm0_input_sweeps_the_pool() -> None:
    cases = m._build_concrete_cases("BLENDVPS", ["xmm", "xmm"], ["xmm0"], [])
    assert [c.operands for c in cases] == [("xmm1", "xmm2")]
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert set(fields) == {"xmm0", "xmm1", "xmm2"}
    assert fields["xmm0"] == m.XMM_VALUES


def test_implicit_xmm0_output_is_pinned() -> None:
    cases = m._build_concrete_cases(
        "PCMPISTRM", ["xmm", "xmm", "imm8"], [], ["xmm0", "flag"]
    )
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert "xmm0" in fields and len(fields["xmm0"]) == 1
    assert "flag" in fields


def test_whole_register_string_compare_outputs_are_pinned() -> None:
    cases = m._build_concrete_cases(
        "PCMPESTRI", ["xmm", "xmm", "imm8"], ["rax", "rdx"], ["rcx", "flag"]
    )
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert len(fields["rcx"]) == 1
    assert len(fields["rax"]) > 1 and len(fields["rdx"]) > 1
    # Every arithmetic flag is written, so the initial word cannot show.
    assert len(fields["flag"]) == 1


def test_partial_register_outputs_elsewhere_stay_swept() -> None:
    # MUL r/m8 leaves RDX untouched and LAHF writes only AH: the initial value
    # must keep varying so a stray write or a lost upper half is visible.
    cases = m._build_concrete_cases("MUL", ["r/m8"], ["rax"], ["rax", "rdx", "flag"])
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert len(fields["rdx"]) > 1


def test_memory_only_m128_rides_the_scratch_window() -> None:
    variants = m._operand_variants("m128", 1, (), memory_index=0)
    assert variants and all(v.is_memory for v in variants)
    for variant in variants:
        assert {f.name for f in variant.varying_fields} == {"scratch_memory"}
        assert variant.asm.startswith(m.PTR_PREFIX[128])


# --- data movement and the MXCSR register --------------------------------------


def build(name: str, form: list[str]):
    spec = DB.instructions[name]
    return m._build_concrete_cases(
        spec.name,
        form,
        spec.implicit_reads,
        spec.implicit_writes,
        value_pool=spec.value_pool,
        mxcsr=spec.mxcsr,
    )


def test_a_qualified_key_names_the_bare_mnemonic() -> None:
    """MOVSD is both the string move expanded from MOVS$(SZ) and the scalar
    SSE2 move; the qualifier keeps the specs apart without renaming either."""
    assert DB.instructions["MOVSD"].args == [[]]
    assert DB.instructions["MOVSD/XMM"].name == "MOVSD"
    assert DB.instructions["CMPSD/XMM"].name == "CMPSD"


def test_scalar_movsd_reads_its_operands_not_the_string_pointers() -> None:
    case = build("MOVSD/XMM", ["xmm", "xmm/m64"])[0]
    names = {field.name for field in case.varying_fields}
    assert "rsi" not in case.fixed_state and "rdi" not in case.fixed_state
    assert not names & {"mem0_value", "mem1_value", "rsi", "rdi"}
    assert m._string_memory_fields("MOVSD", ["xmm", "xmm/m64"]) == ()
    assert m._string_memory_fields("MOVSD") == ("mem0_value", "mem1_value")


def test_scalar_movsd_assembles_to_the_sse2_encoding() -> None:
    from keystone import KS_ARCH_X86, KS_MODE_64, Ks

    assembler = Ks(KS_ARCH_X86, KS_MODE_64)
    assert m._assemble_opcode_hex(assembler, "MOVSD", ["xmm1", "xmm2"]) == "f20f10ca"
    assert m._assemble_opcode_hex(assembler, "MOVSD", []) == "a5"


def test_ldmxcsr_only_loads_legal_control_words() -> None:
    """Bits 16-31 of MXCSR are reserved and #GP when set, so the general
    memory pool cannot feed it."""
    for case in build("LDMXCSR", ["m32"]):
        states = m._build_initial_states(case)
        assert {state["mem0_value"] for state in states} == set(m.MXCSR_VALUES)
        # The initial register still sweeps, so the load is visible whatever
        # it starts from.
        assert {state["mxcsr"] for state in states} == set(m.MXCSR_VALUES)


def test_maskmovdqu_seeds_the_window_it_stores_into() -> None:
    case = build("MASKMOVDQU", ["xmm", "xmm"])[0]
    assert case.fixed_state["rdi"] == m.TEST_MEMORY_ADDRESS
    window = bytes.fromhex(case.fixed_state["scratch_memory"])
    assert len(window) == SCRATCH_MEMORY_SIZE
    assert set(window) == {SCRATCH_FILL}


@pytest.mark.parametrize(
    "name", ["MOVAPS", "MOVUPS", "MOVAPD", "MOVUPD", "MOVDQA", "MOVDQU"]
)
def test_full_width_moves_have_a_store_form(name: str) -> None:
    assert ["m128", "xmm"] in DB.instructions[name].args
    case = build(name, ["m128", "xmm"])[0]
    assert case.operands[0].startswith("xmmword ptr")
    assert {field.name for field in case.varying_fields} == {
        "scratch_memory",
        "xmm2",
    }


def test_movd_and_movq_bridge_the_xmm_file() -> None:
    assert ["xmm", "r32"] in DB.instructions["MOVD"].args
    assert ["r64", "xmm"] in DB.instructions["MOVQ"].args
    case = build("MOVQ", ["r64", "xmm"])[0]
    assert case.operands == ("rax", "xmm2")
