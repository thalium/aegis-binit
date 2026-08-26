from generator.admit_x87_environment_restore_cases import (
    EMPTY,
    MEM0_ADDRESS,
    RESTORED_CONTROL,
    SCRATCH_MEMORY_SIZE,
    X87_TOPS,
    abridged_tag,
    environment_restore_cases,
    full_tag_word,
    logical_tag_classes,
    logical_to_physical,
    payloads_for_variant,
    restored_environment,
)


def image(state: dict) -> bytes:
    data = bytes.fromhex(state["scratch_memory"])
    assert len(data) == SCRATCH_MEMORY_SIZE
    return data


def u16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "little")


def u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def u64(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 8], "little")


def test_restore_cases_are_canonical_physical_four_image_rows() -> None:
    cases = {case.instruction: case for case in environment_restore_cases()}
    assert {instruction: case.opcode for instruction, case in cases.items()} == {
        "FXRSTOR [RBX]": "0fae0b",
        "FRSTOR [RBX]": "dd23",
        "FLDENV [RBX]": "d923",
    }

    for case in cases.values():
        assert len(case.states) == 4
        assert [state["x87_top"] for state in case.states] == [0, 0, 3, 3]
        for state in case.states:
            assert state["rbx"] == MEM0_ADDRESS
            assert len(state["scratch_memory"]) == SCRATCH_MEMORY_SIZE * 2
            assert state["x87_status"] >> 11 & 7 == state["x87_top"]
            assert state["x87_tag"] == 0xFF
            assert {key for key in state if key.startswith("x87_r")} == {
                f"x87_r{physical}" for physical in range(8)
            }
            assert len({state[f"x87_r{physical}"] for physical in range(8)}) == 8
            assert not any(
                key.startswith("x87_st") and key[6:].isdigit() for key in state
            )


def test_fxrstor_image_uses_logical_payload_order_and_physical_abridged_tag() -> None:
    case = next(case for case in environment_restore_cases() if case.instruction == "FXRSTOR [RBX]")
    assert set(payloads_for_variant(0)) == set(payloads_for_variant(1))
    assert {tag_class for variant in (0, 1) for tag_class in logical_tag_classes(variant)} == {
        0,
        1,
        2,
        3,
    }
    for index, state in enumerate(case.states):
        top, variant = X87_TOPS[index // 2], index % 2
        data = image(state)
        fields = restored_environment(top, variant)
        assert u16(data, 0) == RESTORED_CONTROL
        assert u16(data, 2) == fields["status"]
        assert data[4] == abridged_tag(top, logical_tag_classes(variant))
        assert u16(data, 6) == fields["opcode"]
        assert u64(data, 8) == fields["ip"]
        assert u64(data, 16) == fields["dp"]
        assert u32(data, 24) == 0x1F80

        restored_physical = {}
        for logical, payload in enumerate(payloads_for_variant(variant)):
            assert data[32 + logical * 16:42 + logical * 16] == payload.to_bytes(10, "little")
            restored_physical[logical_to_physical(top, logical)] = payload
        assert len(restored_physical) == 8
        assert len(set(restored_physical.values())) == 8
        empty_logical = logical_tag_classes(variant).index(EMPTY)
        assert not data[4] & (1 << logical_to_physical(top, empty_logical))


def test_legacy_images_supply_full_physical_tags_without_payload_inference() -> None:
    cases = {case.instruction: case for case in environment_restore_cases()}
    # These pairs are explicit test vectors, not classifications derived from
    # the f80 bytes above.
    assert logical_tag_classes(0) != logical_tag_classes(1)
    for instruction in ("FRSTOR [RBX]", "FLDENV [RBX]"):
        for index, state in enumerate(cases[instruction].states):
            top, variant = X87_TOPS[index // 2], index % 2
            data = image(state)
            fields = restored_environment(top, variant)
            assert u16(data, 0) == fields["control"]
            assert u16(data, 4) == fields["status"]
            assert u16(data, 8) == full_tag_word(top, logical_tag_classes(variant))
            assert u32(data, 12) == fields["ip"]
            assert u16(data, 18) == fields["opcode"]
            assert u32(data, 20) == fields["dp"]

            if instruction == "FRSTOR [RBX]":
                for logical, payload in enumerate(payloads_for_variant(variant)):
                    assert data[28 + logical * 10:38 + logical * 10] == payload.to_bytes(10, "little")
            else:
                # FLDENV restores only environment fields.  Its would-be f80
                # area stays sentinel-filled, so the physical input file is
                # what verifies payload preservation.
                assert data[28:108] == b"\xa5" * 80
