from db import logical_x87_to_physical_state
from generator.admit_sleigh_candidates import (
    Candidate,
    _memory_fixed_state,
    plan_candidates,
)
from generator.insn_parser import parse_instruction_json
from generator.make_test_cases import REG_VALUES, TEST_MEMORY_ADDRESS


def metadata():
    return parse_instruction_json("generator/data/insn.json")


def candidate(opcode: str, instruction: str) -> Candidate:
    return Candidate(opcode, instruction, [], [])


def test_negative_sleigh_displacement_targets_binit_memory_word() -> None:
    fixed, reason = _memory_fixed_state("MOV qword ptr [R8 + -32],RAX")

    assert reason is None
    assert fixed == {"r8": TEST_MEMORY_ADDRESS + 32}


def test_register_immediate_candidate_reuses_generator_value_domain() -> None:
    plan = plan_candidates([candidate("43ba7c08e001", "MOV R10D,31459452")], metadata())[0]

    assert plan.status == "admissible"
    assert plan.initial_states is not None
    assert len(plan.initial_states) == len(REG_VALUES)
    assert {tuple(state) for state in plan.initial_states} == {("r10",)}


def test_segment_register_candidate_is_not_admitted_without_a_state_policy() -> None:
    plan = plan_candidates(
        [candidate("8c831500f19a", "MOV word ptr [RBX + -1695481835],ES")], metadata()
    )[0]

    assert plan.status == "rejected"
    assert plan.reason == "segment, control, or debug register state is not modeled"


def test_direct_jmp_stops_at_a_mapped_fire_page_successor() -> None:
    plan = plan_candidates([candidate("eb00", "JMP 0")], metadata())[0]

    assert plan.status == "admissible"
    assert plan.initial_states == [{"rip": 0}]


def test_jcc_has_taken_and_not_taken_flag_states() -> None:
    plan = plan_candidates([candidate("7400", "JZ 0")], metadata())[0]

    assert plan.status == "admissible"
    assert plan.initial_states is not None
    assert {state["flag"] for state in plan.initial_states} == {0, 1, 4, 16, 64, 128, 2048, 2261}
    assert all(state["rip"] == 0 for state in plan.initial_states)


def test_indirect_control_flow_stays_outside_the_target_policy() -> None:
    plan = plan_candidates([candidate("ffe0", "JMP RAX")], metadata())[0]

    assert plan.status == "rejected"
    assert plan.reason == "control-flow policy permits only bounded direct JMP/Jcc"


def test_mmx_register_candidate_uses_mmx_state_fields() -> None:
    plan = plan_candidates([candidate("0fefc3", "PXOR MM0,MM3")], metadata())[0]

    assert plan.status == "admissible"
    assert plan.initial_states is not None
    assert {"mm0", "mm3"} == set(plan.initial_states[0])


def test_emms_seeds_the_entire_mmx_file() -> None:
    plan = plan_candidates([candidate("0f77", "EMMS")], metadata())[0]

    assert plan.status == "admissible"
    assert plan.initial_states is not None
    assert len(plan.initial_states) == 3
    assert set(plan.initial_states[0]) == {f"mm{i}" for i in range(8)}


def test_xmm_mmx_conversion_stays_outside_the_mmx_subset() -> None:
    plan = plan_candidates([candidate("0f2dc3", "CVTPS2PI MM0,XMM3")], metadata())[0]

    assert plan.status == "rejected"
    assert plan.reason == "MMX mnemonic is outside the FXSAVE-bounded admission subset"


def test_x87_stack_move_uses_raw_f80_state_and_varies_top() -> None:
    plan = plan_candidates([candidate("d9c1", "FLD ST1")], metadata())[0]

    assert plan.status == "admissible"
    assert plan.initial_states is not None
    assert len(plan.initial_states) == 4
    assert {state["x87_status"] for state in plan.initial_states} == {0, 3 << 11}
    assert {state["x87_top"] for state in plan.initial_states} == {0, 3}
    # FLD's new physical TOP slot is the only initial empty slot.
    assert {state["x87_tag"] for state in plan.initial_states} == {0x7F, 0xFB}
    assert all(
        set(state)
        == {"x87_control", "x87_status", "x87_top", "x87_tag", *[f"x87_r{i}" for i in range(8)]}
        for state in plan.initial_states
    )
    assert all(len(state["x87_r0"]) == 20 for state in plan.initial_states)


def test_logical_x87_fixture_conversion_is_a_small_physical_boundary_helper() -> None:
    physical = logical_x87_to_physical_state({
        "x87_status": 3 << 11,
        "x87_tag": 0x7F,
        **{f"x87_st{i}": f"{i:02x}" * 10 for i in range(8)},
    })

    assert physical["x87_top"] == 3
    assert physical["x87_tag"] == 0xFB  # logical ST7 is physical R2
    assert "x87_st0" not in physical
    assert physical["x87_r3"] == "00" * 10  # logical ST0
    assert physical["x87_r2"] == "07" * 10  # logical ST7


def test_x87_arithmetic_and_typed_memory_remain_outside_phase_one() -> None:
    arithmetic = plan_candidates([candidate("d8c1", "FADD ST0,ST1")], metadata())[0]
    memory = plan_candidates([candidate("d907", "FLD float ptr [RDI]")], metadata())[0]

    assert arithmetic.status == "rejected"
    assert arithmetic.reason == "x87 mnemonic is outside the raw-stack admission subset"
    assert memory.status == "rejected"
    assert memory.reason == "x87 memory operands require a typed floating-memory policy"


def test_mmx_candidates_draw_from_the_lane_boundary_pool() -> None:
    from generator.make_test_cases import MMX_LANE_VALUES, MMX_VALUES

    plan = plan_candidates([candidate("0ffcc1", "PADDB MM0,MM1")], metadata())[0]

    assert plan.status == "admissible"
    assert plan.initial_states is not None
    observed = {state["mm0"] for state in plan.initial_states}
    assert observed == set(MMX_VALUES)
    # Per-lane saturation is unreachable without operands sitting on the byte
    # signed limits; the previous pool held only 0 and 0x8000000000000000.
    assert set(MMX_LANE_VALUES) <= observed
    assert len(plan.initial_states) == len(MMX_VALUES) ** 2


def test_non_mmx_candidates_keep_the_general_purpose_pool() -> None:
    from generator.make_test_cases import REG_VALUES

    plan = plan_candidates([candidate("4801d8", "ADD RAX,RBX")], metadata())[0]

    assert plan.status == "admissible"
    assert plan.initial_states is not None
    assert {state["rax"] for state in plan.initial_states} == set(REG_VALUES)
