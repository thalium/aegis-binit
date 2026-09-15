"""Completeness checks on insn.json itself.

The corpus validator proves that every *declared* field varies. It cannot see
a dimension that was never declared - a conditional instruction that reads no
flags still produces a corpus where every declared field varies, while only
ever testing one branch. These checks cover that blind spot.
"""
from __future__ import annotations

import pytest

from generator.insn_parser import parse_instruction_json

DB = parse_instruction_json("generator/data/insn.json", expand_templates=False)

FCMOV = [
    "FCMOVB", "FCMOVE", "FCMOVBE", "FCMOVU",
    "FCMOVNB", "FCMOVNE", "FCMOVNBE", "FCMOVNU",
]
FCOMI = ["FCOMI", "FCOMIP", "FUCOMI", "FUCOMIP"]

# Operand-less, GPR-destination, or implicit-memory forms with no memory source.
MMX_WITHOUT_MEMORY_SOURCE = {
    "MASKMOVQ", "EMMS", "MOVD", "MOVQ", "PMOVMSKB", "PEXTRW", "MOVNTQ",
}


@pytest.mark.parametrize("name", FCMOV)
def test_conditional_moves_read_the_flags_they_branch_on(name: str) -> None:
    # Without this the condition never varies and only one branch is tested.
    assert "flag" in DB.instructions[name].implicit_reads, name


@pytest.mark.parametrize("name", FCOMI)
def test_comparisons_that_report_in_eflags_declare_it(name: str) -> None:
    # These report in EFLAGS rather than the x87 status word, so the result is
    # only observable if the field is declared.
    assert "flag" in DB.instructions[name].implicit_writes, name


def test_every_x87_conditional_form_is_present() -> None:
    for name in [*FCMOV, *FCOMI]:
        assert name in DB.instructions, name


def test_mmx_register_forms_also_accept_a_memory_source() -> None:
    missing = []
    for name, spec in sorted(DB.instructions.items()):
        if spec.value_pool != "mmx" or name in MMX_WITHOUT_MEMORY_SOURCE:
            continue
        forms = [tuple(f) for f in spec.args]
        for form in forms:
            if len(form) > 1 and form[0] == "mm" and form[1] == "mm":
                if ("mm", "m64", *form[2:]) not in forms:
                    missing.append((name, form))
    assert not missing, f"MMX forms with no memory counterpart: {missing}"


def test_rounding_sensitive_x87_declares_the_control_word() -> None:
    for name in ("FADD", "FDIV", "FMUL", "FSQRT", "FRNDINT", "FIST", "FSTP"):
        assert "x87_control" in DB.instructions[name].implicit_reads, name


SSE_INTEGER_WITHOUT_XMM_FORM = {
    # Operand-less, MMX-only, or GPR/implicit-memory forms with no SSE2
    # counterpart under the same mnemonic.
    "EMMS", "MASKMOVQ", "MOVNTQ", "PSHUFW", "PMOVMSKB", "PEXTRW", "PINSRW",
    # MOVD/MOVQ's SSE2 forms move between register files rather than taking an
    # `xmm, xmm/m128` source, so they are not part of the packed set.
    "MOVD", "MOVQ",
    # PALIGNR's SSSE3 widening carries an immediate, so it is not the bare pair.
    "PALIGNR",
    # The MMX <-> XMM bridges convert or move between the two files; their
    # other operand is the XMM side, not an `xmm, xmm/m128` pair.
    "MOVQ2DQ", "MOVDQ2Q",
    "CVTPI2PS", "CVTPI2PD", "CVTPS2PI", "CVTTPS2PI", "CVTPD2PI", "CVTTPD2PI",
}


def test_every_mmx_form_also_has_its_sse2_widening() -> None:
    """SSE2 re-encodes the MMX integer set at 128 bits under the same
    mnemonic. Anything left behind is a hole no corpus run can reveal."""
    missing = []
    for name, spec in sorted(DB.instructions.items()):
        if spec.value_pool != "mmx" or name in SSE_INTEGER_WITHOUT_XMM_FORM:
            continue
        forms = [tuple(form) for form in spec.args]
        if ("xmm", "xmm/m128") not in forms:
            missing.append(name)
    assert not missing, f"MMX forms with no SSE2 widening: {missing}"


def test_mxcsr_is_declared_explicitly_rather_than_inferred() -> None:
    """The sweep marker is metadata, not a mnemonic-suffix guess: XORPS ends
    in PS and reads no rounding control, CVTSI2SS starts from an integer and
    does."""
    assert DB.instructions["CVTSI2SS"].mxcsr
    assert not DB.instructions["XORPS"].mxcsr
    for name, spec in sorted(DB.instructions.items()):
        # LDMXCSR and STMXCSR carry the register itself through memory.
        if spec.mxcsr and name not in {"LDMXCSR", "STMXCSR", "VLDMXCSR", "VSTMXCSR"}:
            assert any(
                "xmm" in token for form in spec.args for token in form
            ), f"{name} sweeps MXCSR but has no XMM operand"
