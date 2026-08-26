from generator.insn_parser import parse_instruction_json
from generator.make_test_cases import (
    STRING_MEMORY_VALUES,
    TEST_STRING_DEST_ADDRESS,
    TEST_STRING_SOURCE_ADDRESS,
    _assemble_opcode_hex,
    _build_concrete_cases,
    _build_initial_states,
)


ROOT = "generator/data/insn.json"


def string_case(name: str):
    spec = parse_instruction_json(ROOT).instructions[name]
    return _build_concrete_cases(
        spec.name, [], spec.implicit_reads, spec.implicit_writes
    )[0]


def test_movsb_uses_independent_source_and_destination_words() -> None:
    case = string_case("MOVSB")
    states = _build_initial_states(case)

    assert case.fixed_state == {
        "rsi": TEST_STRING_SOURCE_ADDRESS,
        "rdi": TEST_STRING_DEST_ADDRESS,
    }
    assert len(states) == 18  # direction × source word × destination word
    assert {field.name for field in case.varying_fields} == {
        "flag",
        "mem0_value",
        "mem1_value",
    }
    assert {state["mem0_value"] for state in states} == set(STRING_MEMORY_VALUES)
    assert {state["mem1_value"] for state in states} == set(STRING_MEMORY_VALUES)


def test_string_encodings_do_not_depend_on_keystone() -> None:
    assert _assemble_opcode_hex(None, "MOVSB", []) == "a4"
    assert _assemble_opcode_hex(None, "CMPSQ", []) == "48a7"
