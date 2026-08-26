from generator.admit_x87_mmx_memory_cases import (
    F80_BITS,
    MEM0_ADDRESS,
    SCRATCH_MEMORY_SIZE,
    cases,
)


def test_next_mmx_x87_memory_batch_is_physical_and_raw() -> None:
    items = {item.instruction: item for item in cases()}
    assert {item.opcode for item in items.values()} == {
        "dd03", "dd1b", "df03", "df1b", "df2b", "df3b", "dde1", "dbe9", "0f6f03", "0f7f03",
    }
    assert set(items) == {
        "FLD double ptr [RBX]", "FSTP double ptr [RBX]",
        "FILD word ptr [RBX]", "FISTP word ptr [RBX]",
        "FILD qword ptr [RBX]", "FISTP qword ptr [RBX]",
        "FUCOM", "FUCOMI ST0, ST1",
        "MOVQ MM0, qword ptr [RBX]", "MOVQ qword ptr [RBX], MM0",
    }

    expected_slots = {f"x87_r{index}" for index in range(8)}
    for item in items.values():
        assert item.states
        for state in item.states:
            assert state["x87_top"] in {0, 3}
            assert state["x87_status"] >> 11 & 7 == state["x87_top"]
            assert {key for key in state if key.startswith("x87_r")} == expected_slots
            # The canonical physical file carries eight raw-distinct payloads,
            # including payload bytes in an architecturally empty slot.
            assert len({state[key] for key in expected_slots}) == 8
            if "scratch_memory" in state:
                assert state["rbx"] == MEM0_ADDRESS
                assert len(state["scratch_memory"]) == SCRATCH_MEMORY_SIZE * 2
                assert state["scratch_memory"].isalnum()
                assert state["scratch_memory"] == state["scratch_memory"].lower()
            assert not any(
                key.startswith("x87_st") and key[6:].isdigit() for key in state
            )


def test_f80_edge_vectors_and_stack_boundaries_are_present() -> None:
    items = {item.instruction: item for item in cases()}
    raw_values = {
        state[f"x87_r{physical}"]
        for item in items.values()
        for state in item.states
        for physical in range(8)
    }
    assert raw_values == {
        value.to_bytes(10, "little").hex() for value in F80_BITS.values()
    }

    # FLD normally pushes into an empty physical slot and also has two
    # all-live files, which are the masked stack-overflow boundary vectors.
    fld_states = items["FLD double ptr [RBX]"].states
    assert any(state["x87_tag"] != 0xFF for state in fld_states)
    assert {state["x87_top"] for state in fld_states if state["x87_tag"] == 0xFF} == {0, 3}

    # FUCOM/FUCOMI include an empty ST1 at both TOPs for stack underflow, plus
    # ordered less/equal/greater and unordered qNaN operands.
    for instruction in ("FUCOM", "FUCOMI ST0, ST1"):
        states = items[instruction].states
        assert {state["x87_top"] for state in states if state["x87_tag"].bit_count() == 1} == {0, 3}
        assert len([state for state in states if state["x87_tag"].bit_count() == 2]) == 8
    assert all("flag" not in state for state in items["FUCOM"].states)
    assert all(state["flag"] == 0x8D5 for state in items["FUCOMI ST0, ST1"].states)


def test_mmx_memory_cases_request_the_matching_physical_view() -> None:
    items = {item.instruction: item for item in cases()}
    for instruction in ("MOVQ MM0, qword ptr [RBX]", "MOVQ qword ptr [RBX], MM0"):
        for state in items[instruction].states:
            assert state["mm0"] == int.from_bytes(bytes.fromhex(state["x87_r0"])[:8], "little")
