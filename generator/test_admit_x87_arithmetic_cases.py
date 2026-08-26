from generator.admit_x87_arithmetic_cases import (
    CONTROL_BASE,
    PRECISION_CONTROLS,
    ROUNDING_CONTROLS,
    SCRATCH_MEMORY_SIZE,
    X87_TOPS,
    arithmetic_cases,
)


def test_arithmetic_corpus_has_distinct_cases_for_each_numeric_boundary() -> None:
    cases = {case.instruction: case for case in arithmetic_cases()}

    assert set(cases) == {
        "FADD ST0, ST1",
        "FSUB ST0,ST1",
        "FMUL ST1",
        "FDIV ST0,ST1",
        "FRNDINT",
        "FILD dword ptr [RBX]",
        "FISTP dword ptr [RBX]",
        "FISTTP dword ptr [RBX]",
        "FLD float ptr [RBX]",
        "FSTP float ptr [RBX]",
        "FCOM ST2",
    }
    assert all(case.states for case in cases.values())
    for case in cases.values():
        for state in case.states:
            assert state["x87_top"] in X87_TOPS
            assert state["x87_status"] >> 11 & 7 == state["x87_top"]
            assert state["x87_tag"] <= 0xFF
            assert {key for key in state if key.startswith("x87_r")} == {
                f"x87_r{index}" for index in range(8)
            }
            assert not any(
                key.startswith("x87_st") and key[6:].isdigit() for key in state
            )


def test_arithmetic_cases_sweep_rc_pc_and_use_bounded_typed_memory() -> None:
    cases = {case.instruction: case for case in arithmetic_cases()}
    controls = {
        CONTROL_BASE | precision | rounding
        for precision in PRECISION_CONTROLS
        for rounding in ROUNDING_CONTROLS
    }
    assert {state["x87_control"] for state in cases["FADD ST0, ST1"].states} == controls

    for instruction in (
        "FILD dword ptr [RBX]",
        "FISTP dword ptr [RBX]",
        "FISTTP dword ptr [RBX]",
        "FLD float ptr [RBX]",
        "FSTP float ptr [RBX]",
    ):
        for state in cases[instruction].states:
            assert state["rbx"] == 0x6666_6601_0100
            assert len(state["scratch_memory"]) == SCRATCH_MEMORY_SIZE * 2
