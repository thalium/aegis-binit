from __future__ import annotations

MASK64 = (1 << 64) - 1

ENTRY_ADDR = 0x_6666_6666_0000
PAGE_SIZE = 0x1000
STACK_ADDR = 0x200000

MEM0_ADDR = 0x666666010100
MEM0_SIZE = 8
MEM0_PAGE_ADDR = MEM0_ADDR & ~(PAGE_SIZE - 1)

CONTROL_FLOW_TARGET_ADDR = 0x666666661042
CONTROL_FLOW_TARGET_PAGE_ADDR = CONTROL_FLOW_TARGET_ADDR & ~(PAGE_SIZE - 1)

SCALAR_REGISTER_KEYS = ("rax", "rbx", "rcx", "rdx", "r8", "r9", "rbp", "rsp")
INPUT_STATE_KEYS = (*SCALAR_REGISTER_KEYS, "flag", "mem0_value")
OUTPUT_STATE_KEYS = (*SCALAR_REGISTER_KEYS, "flag", "mem0_value")
REGISTER_BITS = {key: 64 for key in OUTPUT_STATE_KEYS}


def has_mem0(state: dict[str, int] | None) -> bool:
    return state is not None and "mem0_value" in state


def row_uses_mem0(row) -> bool:
    return has_mem0(row.initial_state) or has_mem0(row.expected_final_state)


def mem0_bytes(value: int) -> bytes:
    return (value & MASK64).to_bytes(MEM0_SIZE, byteorder="little", signed=False)


def mem0_value(data: bytes | bytearray | list[int] | tuple[int, ...]) -> int:
    return int.from_bytes(bytes(data[:MEM0_SIZE]), byteorder="little", signed=False)
