from generator.admit_x87_mmx_transcendental_shift_cases import cases


def test_transcendental_shift_batch_uses_physical_files_and_bounded_memory() -> None:
    items = {item.instruction: item for item in cases()}
    assert len(items) == 33
    assert {
        "F2XM1", "FYL2X", "FPTAN", "FPATAN", "FYL2XP1", "FSINCOS", "FSIN", "FCOS",
        "FLDL2T", "FLDL2E", "FLDPI", "FLDLG2", "FLDLN2", "FBLD tword ptr [RBX]",
        "FBSTP tword ptr [RBX]", "FISTTP word ptr [RBX]", "FISTTP qword ptr [RBX]",
        "PSRLW MM0, MM1", "PSRAD MM0, MM1", "PADDQ MM0, MM1", "PMADDWD MM0, MM1",
        "PMULHUW MM0, MM1", "PSADBW MM0, MM1", "PAVGB MM0, MM1", "MASKMOVQ MM0, MM1",
    } <= set(items)

    slots = {f"x87_r{index}" for index in range(8)}
    for item in items.values():
        for state in item.states:
            assert state["x87_top"] in {0, 3}
            assert state["x87_status"] >> 11 & 7 == state["x87_top"]
            assert {key for key in state if key.startswith("x87_r")} == slots
            assert len({state[key] for key in slots}) == 8
            if "scratch_memory" in state:
                assert len(state["scratch_memory"]) == 1024
                assert set(state["scratch_memory"]) <= set("0123456789abcdef")
                assert state.get("rbx", state.get("rdi")) == 0x6666_6601_0100


def test_stack_and_mmx_alias_boundary_vectors_are_present() -> None:
    items = {item.instruction: item for item in cases()}
    for instruction in ("FPTAN", "FSINCOS", "FLDL2T", "FLDL2E", "FLDPI", "FLDLG2", "FLDLN2", "FBLD tword ptr [RBX]"):
        states = items[instruction].states
        assert {state["x87_top"] for state in states} == {0, 3}
        assert all(state["x87_tag"].bit_count() == 1 for state in states)

    for item in items.values():
        if item.instruction.endswith("MM0, MM1"):
            for state in item.states:
                for physical in (0, 1):
                    assert state[f"mm{physical}"] == int.from_bytes(
                        bytes.fromhex(state[f"x87_r{physical}"])[:8], "little"
                    )

    for state in items["MASKMOVQ MM0, MM1"].states:
        assert state["rdi"] == 0x6666_6601_0100
        assert "rbx" not in state
