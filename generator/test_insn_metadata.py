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
