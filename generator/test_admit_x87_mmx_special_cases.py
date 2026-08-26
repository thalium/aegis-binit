from generator.admit_x87_mmx_special_cases import cases


def test_mmx_x87_special_batch_is_physical_and_bounded() -> None:
    items = cases()
    assert len(items) == 20
    assert all(len(case.states) == 4 for case in items)
    assert {case.instruction for case in items} >= {
        "POR MM0, MM1", "PSUBW MM0, MM1", "PCMPEQB MM0, MM1",
        "PUNPCKLBW MM0, MM1", "FCHS", "FABS", "FTST", "FLD1", "FLDZ",
    }
    for case in items:
        for state in case.states:
            assert state["x87_top"] in {0, 3}
            assert state["x87_status"] >> 11 & 7 == state["x87_top"]
            assert state["x87_tag"] == 0xff
            assert {key for key in state if key.startswith("x87_r")} == {
                f"x87_r{i}" for i in range(8)
            }
