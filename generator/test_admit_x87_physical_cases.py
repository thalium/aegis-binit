from generator.admit_x87_physical_cases import _low64, physical_cases


def test_physical_x87_cases_do_not_expose_logical_stack_fields() -> None:
    cases = {case.instruction: case for case in physical_cases()}

    assert set(cases) == {
        "MOVQ MM0, MM1",
        "FST ST2",
        "FXSAVE [RBX]",
        "EMMS",
        "MOVD MM0, EAX",
        "MOVD EAX, MM1",
        "PADDB MM0, MM1",
        "FCOM ST1",
        "FXAM",
        "FST ST3",
        "FSTP ST3",
        "FINCSTP",
        "FDECSTP",
        "FXCH ST1",
        "FNSTENV [RBX]",
        "FNSAVE [RBX]",
    }
    for case in cases.values():
        assert len(case.states) == 4
        for state in case.states:
            assert state["x87_top"] in {0, 3}
            assert state["x87_status"] & (7 << 11) == state["x87_top"] << 11
            assert 0 <= state["x87_tag"] <= 0xFF
            assert {key for key in state if key.startswith("x87_r")} == {
                f"x87_r{index}" for index in range(8)
            }
            assert not any(
                key.startswith("x87_st") and key[6:].isdigit() for key in state
            )


def test_alias_cases_request_both_views_of_the_same_physical_slots() -> None:
    cases = {case.instruction: case for case in physical_cases()}

    for state in cases["MOVQ MM0, MM1"].states:
        assert {"mm0", "mm1"} <= state.keys()
    for state in cases["FST ST2"].states:
        destination = (state["x87_top"] + 2) & 7
        assert f"mm{destination}" in state
    for state in cases["FXSAVE [RBX]"].states:
        assert state["rbx"] == 0x6666_6601_0100
        assert state["scratch_memory"] == "00" * 512

    for state in cases["EMMS"].states:
        assert state["x87_top"] in {0, 3}
    for instruction in ("FCOM ST1", "FXAM"):
        assert {state["x87_top"] for state in cases[instruction].states} == {0, 3}
    for instruction in ("FST ST3", "FSTP ST3"):
        for state in cases[instruction].states:
            destination = (state["x87_top"] + 3) & 7
            assert state["x87_tag"] & (1 << destination) == 0
    for instruction in ("FINCSTP", "FDECSTP", "FXCH ST1"):
        assert all(state["x87_status"] & (1 << 9) for state in cases[instruction].states)
    for instruction in ("FNSTENV [RBX]", "FNSAVE [RBX]"):
        for state in cases[instruction].states:
            assert state["scratch_memory"] == "00" * 512
            assert state["x87_tag"] == 1 << state["x87_top"]
    for state in cases["MOVD MM0, EAX"].states:
        assert state["mm0"] == _low64(state["x87_r0"])
    for state in cases["MOVD EAX, MM1"].states:
        assert state["mm1"] == _low64(state["x87_r1"])
    for state in cases["PADDB MM0, MM1"].states:
        assert {"mm0", "mm1"} <= state.keys()
