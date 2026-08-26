from generator.admit_x87_mmx_followup_cases import cases


def test_followup_batch_has_physical_x87_and_mmx_views() -> None:
    items = {item.instruction: item for item in cases()}
    assert len(items) == 34
    assert {
        "FLD extended double ptr [RBX]", "FSTP extended double ptr [RBX]",
        "FST double ptr [RBX]", "FIST word ptr [RBX]", "FCOMPP", "FUCOMPP",
        "FCOMIP ST0, ST1", "FUCOMIP ST0, ST1", "FCMOVB ST0, ST1",
        "FCMOVNB ST0, ST1", "FCMOVBE ST0, ST1", "FCMOVU ST0, ST1",
        "FNSTCW word ptr [RBX]", "FLDCW word ptr [RBX]",
        "FNSTSW word ptr [RBX]", "FNSTSW AX", "PADDW MM0, MM1",
        "PANDN MM0, MM1", "PCMPGTD MM0, MM1", "PACKUSWB MM0, MM1",
    } <= set(items)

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


def test_x87_conditions_and_mmx_aliases_are_observable() -> None:
    items = {item.instruction: item for item in cases()}
    for instruction in ("FCOMPP", "FUCOMPP", "FCOMIP ST0, ST1", "FUCOMIP ST0, ST1"):
        assert {state["x87_top"] for state in items[instruction].states} == {0, 3}

    # Each conditional move has both flag outcomes at each physical TOP.
    for instruction in ("FCMOVB ST0, ST1", "FCMOVNB ST0, ST1", "FCMOVBE ST0, ST1", "FCMOVU ST0, ST1"):
        states = items[instruction].states
        assert len(states) == 4
        assert all("flag" in state for state in states)
        assert len({state["flag"] for state in states}) == 2

    for item in items.values():
        if item.instruction.endswith("MM0, MM1"):
            for state in item.states:
                for physical in (0, 1):
                    assert state[f"mm{physical}"] == int.from_bytes(
                        bytes.fromhex(state[f"x87_r{physical}"])[:8], "little"
                    )
