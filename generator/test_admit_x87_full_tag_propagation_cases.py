from generator.admit_x87_full_tag_propagation_cases import full_tag_propagation_cases
from generator.admit_x87_environment_restore_cases import SCRATCH_MEMORY_SIZE, X87_TOPS


def test_full_tag_sequences_are_bounded_and_use_restore_images() -> None:
    cases = {case.instruction: case for case in full_tag_propagation_cases()}
    assert {instruction: case.opcode for instruction, case in cases.items()} == {
        "FRSTOR [RBX]; FST ST2; FNSAVE [RBX]": "dd23ddd2dd33",
        "FRSTOR [RBX]; FSTP ST2; FNSAVE [RBX]": "dd23dddadd33",
        "FRSTOR [RBX]; FLD ST2; FNSAVE [RBX]": "dd23d9c2dd33",
        "FRSTOR [RBX]; FXCH ST3; FNSAVE [RBX]": "dd23d9cbdd33",
        "FRSTOR [RBX]; FADD ST0, ST2; FNSAVE [RBX]": "dd23d8c2dd33",
        "FRSTOR [RBX]; FCMOVB ST0, ST3; FNSAVE [RBX]": "dd23dac3dd33",
    }
    for case in cases.values():
        assert len(bytes.fromhex(case.opcode)) <= 15
        assert case.opcode.startswith("dd23")
        assert case.opcode.endswith("dd33")
        assert [state["x87_top"] for state in case.states] == [0, 0, 3, 3]
        for state in case.states:
            assert state["rbx"] == 0x6666_6601_0100
            assert len(state["scratch_memory"]) == SCRATCH_MEMORY_SIZE * 2
            assert state["x87_tag"] == 0xFF
            assert {key for key in state if key.startswith("x87_r")} == {
                f"x87_r{physical}" for physical in range(8)
            }


def test_fcmov_sequence_makes_its_condition_explicit() -> None:
    case = next(
        case
        for case in full_tag_propagation_cases()
        if case.instruction.startswith("FRSTOR [RBX]; FCMOVB")
    )
    assert all(state["flag"] & 1 for state in case.states)
    for other in full_tag_propagation_cases():
        if other.instruction != case.instruction:
            assert all("flag" not in state for state in other.states)
