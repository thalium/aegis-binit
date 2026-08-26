from generator.admit_x87_remaining_mnemonic_cases import cases


def test_remaining_long_mode_x87_mnemonic_families_are_physical() -> None:
    items = {item.instruction: item for item in cases()}
    assert len(items) == 29
    assert {
        "FIADD dword ptr [RBX]", "FIMUL dword ptr [RBX]", "FICOM dword ptr [RBX]",
        "FICOMP dword ptr [RBX]", "FISUB dword ptr [RBX]", "FISUBR dword ptr [RBX]",
        "FIDIV dword ptr [RBX]", "FIDIVR dword ptr [RBX]", "FSUBR ST0,ST1",
        "FDIVR ST0,ST1", "FADDP", "FMULP", "FSUBP", "FSUBRP", "FDIVP",
        "FDIVRP", "FCOMP", "FUCOMP", "FFREEP ST1", "FNOP", "FNCLEX",
        "FCLEX", "FINIT", "WAIT", "FSTENV [RBX]", "FSAVE [RBX]",
        "FSTCW word ptr [RBX]", "FSTSW word ptr [RBX]", "FSTSW AX",
    } == set(items)

    slots = {f"x87_r{index}" for index in range(8)}
    for item in items.values():
        assert item.states
        for state in item.states:
            assert state["x87_top"] in {0, 3}
            assert state["x87_status"] >> 11 & 7 == state["x87_top"]
            assert {key for key in state if key.startswith("x87_r")} == slots
            assert len({state[key] for key in slots}) == 8
            assert not any(key.startswith("x87_st") and key[6:].isdigit() for key in state)
            if "scratch_memory" in state:
                assert state["rbx"] == 0x6666_6601_0100
                assert len(state["scratch_memory"]) == 1024
                assert set(state["scratch_memory"]) <= set("0123456789abcdef")


def test_no_wait_waiting_and_pop_forms_have_boundary_inputs() -> None:
    items = {item.instruction: item for item in cases()}
    for instruction in ("FNCLEX", "FCLEX", "FINIT", "WAIT"):
        assert {state["x87_top"] for state in items[instruction].states} == {0, 3}

    for instruction in ("FADDP", "FMULP", "FSUBP", "FSUBRP", "FDIVP", "FDIVRP", "FCOMP", "FUCOMP"):
        assert all(state["x87_tag"].bit_count() == 2 for state in items[instruction].states)
    assert all(state["x87_tag"] == 0xFF for state in items["FFREEP ST1"].states)
