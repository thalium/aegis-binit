"""AVX/AVX2 groundwork: the `ymm` tokens, the 256-bit pools and the `avx`
spec flag.

A VEX-encoded form differs from its legacy twin in three observable ways the
generator has to carry: every vector operand lives in a 256-bit register, so
even an `xmm` operand is backed by its `ymmN` state field; the register
destination is written in full and never read, so it is seeded rather than
swept; and the compares take 32 predicates instead of 8.
"""
from __future__ import annotations

import pytest

from generator import make_test_cases as m
from generator.insn_parser import parse_instruction_json
from generator.x87_images import SCRATCH_FILL, SCRATCH_MEMORY_SIZE

DB = parse_instruction_json("generator/data/insn.json", expand_templates=True)

AVX_SPECS = {name: spec for name, spec in DB.instructions.items() if spec.avx}


# --- value pool --------------------------------------------------------------


def test_pool_is_256_bit_and_deduplicated() -> None:
    assert len(set(m.YMM_VALUES)) == len(m.YMM_VALUES)
    for value in m.YMM_VALUES:
        assert 0 <= value < (1 << 256)


def test_pool_size_stays_in_budget() -> None:
    # Three-operand forms sweep two of these against each other.
    assert 40 <= len(m.YMM_VALUES) <= 50


def test_every_xmm_pattern_is_present_in_both_halves() -> None:
    for value in m.XMM_VALUES:
        assert m._ymm_from_halves(value, value) in m.YMM_VALUES


def test_pool_has_asymmetric_halves() -> None:
    lows = [v for v in m.YMM_VALUES if v and (v >> 128) == 0]
    highs = [v for v in m.YMM_VALUES if v and (v & m.MASK128) == 0]
    assert lows and highs


def test_mixed_lane_vectors_have_distinct_lanes() -> None:
    f32 = m._f32x8(m.SSE_F32_SPECIALS[:8])
    lanes = [(f32 >> (32 * i)) & 0xFFFFFFFF for i in range(8)]
    assert len(set(lanes)) == 8
    assert f32 in m.YMM_VALUES
    f64 = m._f64x4(m.SSE_F64_SPECIALS[:4])
    lanes = [(f64 >> (64 * i)) & m.MASK64 for i in range(4)]
    assert len(set(lanes)) == 4
    assert f64 in m.YMM_VALUES


def test_destination_seed_has_a_distinct_byte_in_every_position() -> None:
    data = m.YMM_DEST_SEED.to_bytes(32, "little")
    assert len(set(data)) == 32
    # Both halves populated: a VEX.128 form must be seen zeroing the top.
    assert m.YMM_DEST_SEED >> 128 != 0
    assert m.YMM_DEST_SEED & m.MASK128 != 0


def test_mask_pool_selects_by_lane_sign_bits() -> None:
    assert 0 in m.YMM_MASK_VALUES
    assert (1 << 256) - 1 in m.YMM_MASK_VALUES
    assert m._ymm_from_halves(m.MASK128, 0) in m.YMM_MASK_VALUES
    assert len(m.YMM_MASK_VALUES) < len(m.YMM_VALUES) // 4


# --- state encoding ----------------------------------------------------------


@pytest.mark.parametrize("index", range(16))
def test_every_ymm_register_encodes_as_64_hex_digits(index: int) -> None:
    name = f"ymm{index}"
    assert name in m.YMM_REGISTER_FIELDS
    assert name in m.NON_REGISTER_STATE_FIELDS
    for value in m.YMM_VALUES:
        encoded = m._encode_state_value(name, value)
        assert isinstance(encoded, str) and len(encoded) == 64
        assert int.from_bytes(bytes.fromhex(encoded), "little") == value


def test_encoding_is_little_endian() -> None:
    assert m._encode_state_value("ymm0", 1) == "01" + "00" * 31
    assert m._encode_state_value("ymm0", 1 << 248) == "00" * 31 + "01"


def test_out_of_range_ymm_value_is_rejected() -> None:
    with pytest.raises(ValueError, match="ymm register value out of range"):
        m._encode_state_value("ymm0", 1 << 256)


# --- operand tokens ----------------------------------------------------------


def test_ymm_token_is_a_256_bit_register() -> None:
    assert m._is_ymm_register("ymm")
    assert m._operand_bits("ymm") == 256
    assert not m._supports_memory("ymm")
    assert m._operand_bits("ymm/m256") == 256
    assert m._supports_memory("ymm/m256")
    assert m._memory_pointer_prefix("ymm/m256") == "ymmword ptr "
    assert m._memory_pointer_prefix("m256") == "ymmword ptr "


def test_ymm_tokens_need_the_avx_flag() -> None:
    with pytest.raises(ValueError, match="need an AVX spec"):
        m._build_concrete_cases("VPADDB", ["ymm", "ymm", "ymm/m256"])


def test_vex_xmm_operands_are_backed_by_ymm_fields() -> None:
    cases = m._build_concrete_cases("VPADDB", ["xmm", "xmm", "xmm"], avx=True)
    assert [c.operands for c in cases] == [("xmm1", "xmm2", "xmm3")]
    assert {f.name for f in cases[0].varying_fields} == {"ymm1", "ymm2", "ymm3"}


def test_the_register_destination_is_seeded_not_swept() -> None:
    cases = m._build_concrete_cases("VPADDB", ["ymm", "ymm", "ymm/m256"], avx=True)
    for case in cases:
        fields = {f.name: f.values for f in case.varying_fields}
        assert fields["ymm1"] == (m.YMM_DEST_SEED,)
        assert fields["ymm2"] == m.YMM_VALUES


@pytest.mark.parametrize("name", sorted(m.AVX_SOURCE_FIRST_OPERAND_OPS))
def test_a_first_operand_that_is_read_keeps_the_sweep(name: str) -> None:
    spec = AVX_SPECS[name]
    form = spec.args[0]
    cases = m._build_concrete_cases(
        name,
        form,
        implicit_reads=spec.implicit_reads,
        implicit_writes=spec.implicit_writes,
        avx=True,
    )
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert fields["ymm1"] == m.YMM_VALUES


def test_mask_operands_sweep_the_mask_pool() -> None:
    cases = m._build_concrete_cases(
        "VBLENDVPS", ["ymm", "ymm", "ymm", "ymm"], avx=True
    )
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert fields["ymm4"] == m.YMM_MASK_VALUES
    cases = m._build_concrete_cases("VMASKMOVPS", ["m256", "ymm", "ymm"], avx=True)
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert fields["ymm2"] == m.YMM_MASK_VALUES
    assert fields["ymm3"] == m.YMM_VALUES


def test_implicit_xmm_registers_become_ymm_fields() -> None:
    cases = m._build_concrete_cases(
        "VPCMPISTRM", ["xmm", "xmm", "imm8"], [], ["xmm0", "flag"], avx=True
    )
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert "xmm0" not in fields
    assert fields["ymm0"] == (m.YMM_DEST_SEED,)


def test_vzeroupper_sees_populated_upper_halves() -> None:
    spec = AVX_SPECS["VZEROUPPER"]
    cases = m._build_concrete_cases(
        "VZEROUPPER",
        [],
        implicit_reads=spec.implicit_reads,
        implicit_writes=spec.implicit_writes,
        avx=True,
    )
    fields = {f.name: f.values for f in cases[0].varying_fields}
    assert fields["ymm1"] == m.YMM_VALUES
    assert fields["ymm8"] == fields["ymm15"] == (m.YMM_DEST_SEED,)


# --- memory operands ---------------------------------------------------------


def test_256_bit_memory_operand_is_centred_in_the_scratch_window() -> None:
    images = m._sse_memory_images(256)
    assert len(images) == len(set(images))
    for image in images:
        data = bytes.fromhex(image)
        assert len(data) == SCRATCH_MEMORY_SIZE
        assert data[: m.SSE_OPERAND_OFFSET] == bytes(
            [SCRATCH_FILL] * m.SSE_OPERAND_OFFSET
        )
        assert data[m.SSE_OPERAND_OFFSET + 32 :] == bytes(
            [SCRATCH_FILL] * (SCRATCH_MEMORY_SIZE - m.SSE_OPERAND_OFFSET - 32)
        )
    seeded = {
        int.from_bytes(
            bytes.fromhex(image)[m.SSE_OPERAND_OFFSET : m.SSE_OPERAND_OFFSET + 32],
            "little",
        )
        for image in images
    }
    assert seeded == set(m.YMM_VALUES)
    # 32-byte aligned, or every VMOVAPS ymm case would fault.
    assert m.SSE_MEMORY_ADDRESS % 32 == 0


def test_vex_memory_forms_are_absolute_and_base_plus_index() -> None:
    variants = m._operand_variants("ymm/m256", 2, (), memory_index=0, avx=True)
    assert variants[0].asm == "ymm3"
    memory = [v.asm for v in variants[1:]]
    assert len(memory) == 2
    assert hex(m.SSE_MEMORY_ADDRESS) in memory[0]
    assert m.MEMORY_INDEX_REG in memory[1]
    variants = m._operand_variants("m256", 0, (), memory_index=0, avx=True)
    assert [v.is_memory for v in variants] == [True, True]


# --- compares ----------------------------------------------------------------


def test_vex_compares_take_all_32_predicates() -> None:
    cases = m._build_concrete_cases(
        "VCMPPS", ["ymm", "ymm", "ymm", "imm8"], mxcsr=True, avx=True
    )
    assert sorted(int(c.operands[3], 16) for c in cases) == list(range(32))
    for case in cases:
        field = next(f for f in case.varying_fields if f.name == "mxcsr")
        assert field.values == (m.MXCSR_DEFAULT, m.MXCSR_DAZ)


def test_arithmetic_keeps_the_full_mxcsr_sweep() -> None:
    cases = m._build_concrete_cases(
        "VADDPS", ["ymm", "ymm", "ymm"], mxcsr=True, avx=True
    )
    field = next(f for f in cases[0].varying_fields if f.name == "mxcsr")
    assert field.values == m.MXCSR_VALUES


# --- metadata ----------------------------------------------------------------


def test_every_vex_mnemonic_declares_the_flag() -> None:
    for name, spec in DB.instructions.items():
        uses_ymm = any(
            token in {"ymm", "ymm/m256", "m256"} for form in spec.args for token in form
        )
        if name.startswith("V") and any(
            m._is_vector_register(t) or m._is_vector_memory(t)
            for form in spec.args
            for t in form
        ):
            assert spec.avx, name
        if uses_ymm:
            assert spec.avx, name


@pytest.mark.parametrize("name", sorted(AVX_SPECS))
def test_float_flag_mirrors_the_legacy_form(name: str) -> None:
    legacy = DB.instructions.get(name[1:] + "/XMM") or DB.instructions.get(name[1:])
    if legacy is None or name in {"VMOVSS", "VMOVSD"}:
        return
    assert AVX_SPECS[name].mxcsr == legacy.mxcsr


def test_approximations_and_gathers_are_left_out() -> None:
    for name in ("VRCPPS", "VRCPSS", "VRSQRTPS", "VRSQRTSS", "VCVTPH2PS", "VCVTPS2PH"):
        assert name not in DB.instructions
    assert not any("GATHER" in name for name in DB.instructions)


@pytest.fixture(scope="module")
def assembler():
    keystone = pytest.importorskip("keystone")
    return keystone.Ks(keystone.KS_ARCH_X86, keystone.KS_MODE_64)


@pytest.mark.parametrize(
    "name", ["VADDPS", "VCMPPD", "VPBLENDVB", "VCVTPD2DQX", "VMOVQ", "VPEXTRW"]
)
def test_concrete_cases_assemble_with_distinct_encodings(assembler, name: str) -> None:
    spec = AVX_SPECS[name]
    encodings: dict[str, tuple[str, ...]] = {}
    for form in spec.args:
        for case in m._build_concrete_cases(
            name,
            form,
            implicit_reads=spec.implicit_reads,
            implicit_writes=spec.implicit_writes,
            mxcsr=spec.mxcsr,
            avx=True,
        ):
            opcode = m._assemble_opcode_hex(assembler, name, list(case.operands))
            assert opcode not in encodings, (case.operands, encodings[opcode])
            encodings[opcode] = case.operands
            probe = m.ConcreteInstructionCase(
                operands=case.operands,
                varying_fields=tuple(
                    m.StateField(f.name, f.values[-1:]) for f in case.varying_fields
                ),
                fixed_state=case.fixed_state,
            )
            state = m._build_initial_states(probe)[0]
            assert not any(key in m.XMM_REGISTER_FIELDS for key in state)
            for key, value in state.items():
                if key in m.YMM_REGISTER_FIELDS:
                    assert isinstance(value, str) and len(value) == 64


def test_narrow_pd_conversions_use_the_x_suffixed_mnemonic() -> None:
    # Keystone assembles `vcvtpd2dq xmm, [mem]` as the VEX.256 form; the
    # 128-bit memory source needs the disambiguating suffix.
    for name in ("VCVTPD2DQ", "VCVTPD2PS", "VCVTTPD2DQ"):
        assert ["xmm", "m128"] not in AVX_SPECS[name].args
        assert AVX_SPECS[name + "X"].args == [["xmm", "m128"]]
