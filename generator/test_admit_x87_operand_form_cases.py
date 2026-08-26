from generator.admit_x87_operand_form_cases import cases


def test_x87_scalar_operand_forms_are_physical_and_raw() -> None:
    items = {item.instruction: item for item in cases()}
    assert len(items) == 32
    assert {
        "FST float ptr [RBX]", "FIST dword ptr [RBX]", "FIADD word ptr [RBX]",
        "FICOMP word ptr [RBX]", "FIDIVR word ptr [RBX]", "FADD float ptr [RBX]",
        "FMUL double ptr [RBX]", "FSUBR float ptr [RBX]", "FDIVR double ptr [RBX]",
        "FCOM float ptr [RBX]", "FCOMP double ptr [RBX]", "FADD ST1, ST0",
        "FMUL ST2", "FSUB ST1,ST0", "FDIV ST1,ST0",
    } <= set(items)

    slots = {f"x87_r{index}" for index in range(8)}
    for item in items.values():
        assert len(item.states) == 4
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


def test_comparison_and_register_destination_forms_have_both_tops() -> None:
    items = {item.instruction: item for item in cases()}
    for instruction in ("FICOM word ptr [RBX]", "FICOMP word ptr [RBX]", "FCOM float ptr [RBX]", "FCOM double ptr [RBX]", "FCOMP float ptr [RBX]", "FCOMP double ptr [RBX]"):
        assert {state["x87_top"] for state in items[instruction].states} == {0, 3}

    for instruction in ("FADD ST1, ST0", "FMUL ST2", "FSUBR ST1,ST0", "FSUB ST1,ST0", "FDIVR ST1,ST0", "FDIV ST1,ST0"):
        assert all(state["x87_tag"].bit_count() == 2 for state in items[instruction].states)
