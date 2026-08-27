#!/usr/bin/env python3
"""Prepare vetted SLEIGH constructor candidates for Binit/Aegis.

This tool deliberately accepts a narrow raw-byte subset.  It reuses the state
matrix from :mod:`make_test_cases` for ordinary GPR instructions and emits a
reviewable plan before it can insert anything.  It never manufactures Aegis
results: run ``aegis/just run`` after insertion before treating a candidate as
a regression case.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

if __package__:
    from .insn_parser import InstructionDatabase, InstructionSpec, parse_instruction_json
    from .make_test_cases import (
        FLAG_VALUES,
        MANY_OPERAND_VALUES,
        MMX_VALUES,
        REG_VALUES,
        TEST_MEMORY_ADDRESS,
        _canonical_implicit_state_field,
        _state_values_for_effective_operand_count,
    )
else:
    from insn_parser import InstructionDatabase, InstructionSpec, parse_instruction_json
    from make_test_cases import (
        FLAG_VALUES,
        MANY_OPERAND_VALUES,
        MMX_VALUES,
        REG_VALUES,
        TEST_MEMORY_ADDRESS,
        _canonical_implicit_state_field,
        _state_values_for_effective_operand_count,
    )

HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
REGISTER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(R(?:1[0-5]|[0-9]|AX|BX|CX|DX|SI|DI|BP|SP)(?:B|W|D)?|"
    r"[RE]?(?:AX|BX|CX|DX|SI|DI|BP|SP)|[ABCD][HL]|SPL|BPL|SIL|DIL|CL)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
MEMORY_RE = re.compile(r"(?:[A-Z]{2}:)?\[([^]]+)\]", re.IGNORECASE)
INDEX_RE = re.compile(r"\b(R(?:1[0-5]|[0-9]|AX|BX|CX|DX|SI|DI|BP|SP))\s*\*\s*([1248])\b", re.IGNORECASE)
DIRECT_BRANCH_OFFSET_RE = re.compile(r"^[+-]?(?:0x[0-9a-f]+|\d+)$", re.IGNORECASE)
FIRE_PAGE_SIZE = 0x1000
JCC_MNEMONICS = {
    "JA", "JAE", "JB", "JBE", "JC", "JE", "JG", "JGE", "JL", "JLE", "JNA", "JNAE",
    "JNB", "JNBE", "JNC", "JNE", "JNG", "JNGE", "JNL", "JNLE", "JNO", "JNP", "JNS",
    "JNZ", "JO", "JP", "JPE", "JPO", "JS", "JZ",
}

# These are deliberately not inferred from a rendered instruction.  The
# generator has no state policy for their implicit memory, privilege, or host
# interaction, even when their explicit operands happen to be registers.
UNSAFE_MNEMONICS = {
    "CPUID", "HLT", "IN", "INSB", "INSD", "INSW", "INT", "INT1", "INT3", "INTO",
    "INVD", "INVLPG", "IRET", "IRETD", "IRETQ", "LGDT", "LIDT", "LLDT", "LMSW",
    "MOVCR", "MOVDR", "OUT", "OUTSB", "OUTSD", "OUTSW", "RDMSR", "RDPMC", "RDRAND",
    "RDSEED", "RDTSCP", "RSM", "SMSW", "STI", "SYSENTER", "SYSEXIT", "SYSCALL",
    "SYSRET", "VMCALL", "VMCLEAR", "VMLAUNCH", "VMPTRLD", "VMPTRST", "VMREAD",
    "VMRESUME", "VMRUN", "VMWRITE", "VMXOFF", "VMXON", "WRMSR", "WRSSD", "WRUSS",
    "XGETBV", "XSETBV",
}
VECTOR_MARKERS = ("XMM", "YMM", "ZMM", "K")
MMX_REGISTER_RE = re.compile(r"(?<![A-Za-z0-9_])MM[0-7](?![A-Za-z0-9_])", re.IGNORECASE)
X87_REGISTER_RE = re.compile(r"(?<![A-Za-z0-9_])ST(?:\([0-7]\)|[0-7])?(?![A-Za-z0-9_])", re.IGNORECASE)
UNMODELED_REGISTER_RE = re.compile(r"\b(?:CS|DS|ES|FS|GS|SS|CR\d+|DR\d+|TR\d+)\b", re.IGNORECASE)

# The Aegis harness restores and captures the shared x87/MMX register file
# with FXSAVE/FXRSTOR around each one-instruction test. MMX is a deliberately
# narrow subset because its visible state is only GPRs, the modeled memory word,
# and low 64-bit FPU-slot views.
MMX_SAFE_MNEMONICS = {
    "EMMS", "MOVD", "MOVQ", "PACKSSDW", "PACKSSWB", "PACKUSWB",
    "PADDB", "PADDD", "PADDQ", "PADDSB", "PADDSW", "PADDUSB", "PADDUSW", "PADDW",
    "PAND", "PANDN", "PAVGB", "PAVGW", "PCMPEQB", "PCMPEQD", "PCMPEQW",
    "PCMPGTB", "PCMPGTD", "PCMPGTW", "PMADDWD", "PMAXSW", "PMAXUB", "PMINSW",
    "PMINUB", "PMULHUW", "PMULHW", "PMULLW", "PMULUDQ", "POR", "PSADBW",
    "PSLLD", "PSLLQ", "PSLLW", "PSRAD", "PSRLD", "PSRLQ", "PSRLW", "PSRAW",
    "PSUBB", "PSUBD", "PSUBQ", "PSUBSB", "PSUBSW", "PSUBUSB", "PSUBUSW", "PSUBW",
    "PUNPCKHBW", "PUNPCKHDQ", "PUNPCKHWD", "PUNPCKLBW", "PUNPCKLDQ", "PUNPCKLWD",
    "PXOR", "PSHUFW", "PINSRW", "PEXTRW",
}

# Phase one contains no arithmetic, conversion, comparison, or environment
# instructions. It validates raw f80 stack transport before the emulator's f80
# numeric oracle is admitted.
X87_SAFE_MNEMONICS = {"FLD", "FST", "FSTP", "FXCH", "FFREE", "FINIT", "FNINIT"}
X87_F80_VALUES = (
    "00000000000000000000",  # +0
    "0000000000000080ff3f",  # +1
    "0000000000000080ffbf",  # -1
    "00000000000000800040",  # +2
)
X87_CONTROL = 0x037F
X87_TOPS = (0, 3)


def _has_mmx_state(instruction: str, mnemonic: str) -> bool:
    return mnemonic == "EMMS" or MMX_REGISTER_RE.search(instruction) is not None


def _has_x87_state(instruction: str, mnemonic: str) -> bool:
    return mnemonic in X87_SAFE_MNEMONICS or X87_REGISTER_RE.search(instruction) is not None


def _mmx_spec(mnemonic: str) -> InstructionSpec:
    return InstructionSpec(
        name=mnemonic,
        args=[],
        url="https://www.felixcloutier.com/x86/mmx",
        implicit_reads=[],
        implicit_writes=[],
        stack_read=False,
        stack_write=False,
        value_pool="mmx",
        undefined_flags=[],
        control_flow=False,
        source_key=mnemonic,
    )


def _x87_spec(mnemonic: str) -> InstructionSpec:
    return InstructionSpec(
        name=mnemonic,
        args=[],
        url="https://www.felixcloutier.com/x86/x87-fpu",
        implicit_reads=[],
        implicit_writes=[],
        stack_read=False,
        stack_write=False,
        value_pool="x87",
        undefined_flags=[],
        control_flow=False,
        source_key=mnemonic,
    )


def _candidate_spec(
    metadata: InstructionDatabase, mnemonic: str, is_mmx: bool, is_x87: bool
) -> InstructionSpec | None:
    return (
        metadata.instructions.get(mnemonic)
        or (_mmx_spec(mnemonic) if is_mmx else None)
        or (_x87_spec(mnemonic) if is_x87 else None)
    )


@dataclass(frozen=True)
class Candidate:
    opcode: str
    instruction: str
    newly_covered: list[dict[str, Any]]
    constructor_path: list[dict[str, Any]]


@dataclass
class PlannedCandidate:
    opcode: str
    instruction: str
    mnemonic: str
    newly_covered: list[dict[str, Any]]
    constructor_path: list[dict[str, Any]]
    status: str
    reason: str | None
    initial_states: list[dict[str, Any]] | None


def _parent_register(name: str) -> str | None:
    name = name.lower()
    fixed = {
        "al": "rax", "ah": "rax", "ax": "rax", "eax": "rax", "rax": "rax",
        "bl": "rbx", "bh": "rbx", "bx": "rbx", "ebx": "rbx", "rbx": "rbx",
        "cl": "rcx", "ch": "rcx", "cx": "rcx", "ecx": "rcx", "rcx": "rcx",
        "dl": "rdx", "dh": "rdx", "dx": "rdx", "edx": "rdx", "rdx": "rdx",
        "sil": "rsi", "si": "rsi", "esi": "rsi", "rsi": "rsi",
        "dil": "rdi", "di": "rdi", "edi": "rdi", "rdi": "rdi",
        "bpl": "rbp", "bp": "rbp", "ebp": "rbp", "rbp": "rbp",
        "spl": "rsp", "sp": "rsp", "esp": "rsp", "rsp": "rsp",
    }
    if name in fixed:
        return fixed[name]
    match = re.fullmatch(r"r(1[0-5]|[0-9])([bwd])?", name)
    return f"r{match.group(1)}" if match else None


def _mnemonic(instruction: str) -> str | None:
    parts = instruction.split(maxsplit=1)
    return parts[0].upper() if parts else None


def _load_candidates(path: Path) -> list[Candidate]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("candidate JSON must be an array")
    candidates = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"candidate {index}: expected object")
        opcode, instruction = item.get("opcode"), item.get("instruction")
        if not isinstance(opcode, str) or not opcode or len(opcode) % 2 or not HEX_RE.fullmatch(opcode):
            raise ValueError(f"candidate {index}: invalid opcode")
        if not isinstance(instruction, str) or not _mnemonic(instruction):
            raise ValueError(f"candidate {index}: invalid instruction")
        candidates.append(Candidate(
            opcode=opcode.lower(), instruction=instruction,
            newly_covered=item.get("newly_covered", []),
            constructor_path=item.get("constructor_path", []),
        ))
    return candidates


def _memory_fixed_state(instruction: str) -> tuple[dict[str, int], str | None]:
    """Map a simple 64-bit base/index address to Binit's modeled memory word."""
    matches = MEMORY_RE.findall(instruction)
    if not matches:
        return {}, None
    if len(matches) != 1:
        return {}, "multiple memory operands are not supported"
    if re.search(r"\b(?:FS|GS|CS|DS|ES|SS):", instruction, re.IGNORECASE):
        return {}, "segment-override memory is not modeled"
    expression = matches[0]
    if re.search(r"\b(?:EAX|EBX|ECX|EDX|ESI|EDI|EBP|ESP|R[0-9]+D)\b", expression, re.IGNORECASE):
        return {}, "32-bit addressing is not modeled"
    if "rsp" in expression.lower():
        return {}, "stack-relative memory is not admitted as a raw candidate"

    registers = [_parent_register(match.group(0)) for match in REGISTER_RE.finditer(expression)]
    if not registers or any(register is None for register in registers):
        return {}, "memory expression has no supported 64-bit base register"
    index_match = INDEX_RE.search(expression)
    index = _parent_register(index_match.group(1)) if index_match else None
    scale = int(index_match.group(2)) if index_match else 1
    # Exactly one remaining register supplies the base.  Absolute and index-only
    # addresses are rejected rather than relying on accidental low-address maps.
    bases = [register for register in registers if register != index]
    if len(bases) != 1:
        return {}, "memory expression is not a simple base/index address"
    base = bases[0]
    displacement_text = expression
    if index_match:
        displacement_text = displacement_text.replace(index_match.group(0), "")
    displacement_text = re.sub(r"\bR(?:1[0-5]|[0-9]|AX|BX|CX|DX|SI|DI|BP)\b", "", displacement_text, flags=re.IGNORECASE)
    # SLEIGH renders a negative displacement as ``+ -32``; normalize that
    # spelling before extracting the one permitted displacement.
    displacement_text = re.sub(r"\+\s*-", "-", displacement_text)
    displacement_text = re.sub(r"-\s*-", "+", displacement_text)
    numbers = re.findall(r"([+-])\s*(0x[0-9a-f]+|\d+)", displacement_text, re.IGNORECASE)
    if len(numbers) > 1:
        return {}, "memory expression has more than one displacement"
    displacement = 0
    if numbers:
        sign, number = numbers[0]
        displacement = int(number, 0) * (-1 if sign == "-" else 1)
    fixed = {base: TEST_MEMORY_ADDRESS - displacement}
    if index:
        fixed[index] = 0
    # Index zero makes scale irrelevant and leaves the modeled eight-byte word at
    # TEST_MEMORY_ADDRESS.  The admitted subset has one explicit memory operand.
    return fixed, None


def _register_fields(instruction: str, spec: InstructionSpec) -> tuple[list[str], str | None]:
    if UNMODELED_REGISTER_RE.search(instruction):
        return [], "segment, control, or debug register state is not modeled"
    if any(re.search(rf"\b{marker}", instruction, re.IGNORECASE) for marker in VECTOR_MARKERS):
        return [], "vector or mask register state is not modeled"
    fields: list[str] = []
    for match in REGISTER_RE.finditer(instruction):
        parent = _parent_register(match.group(0))
        if parent is None:
            return [], f"unsupported register {match.group(0)}"
        if parent not in fields:
            fields.append(parent)
    for match in MMX_REGISTER_RE.finditer(instruction):
        field = match.group(0).lower()
        if field not in fields:
            fields.append(field)
    # EMMS has no explicit operands. Seed the entire physical MMX file so its
    # initial x87/MMX mode is deterministic rather than inserting `[{}]`.
    if spec.name == "EMMS":
        fields.extend(field for field in (f"mm{i}" for i in range(8)) if field not in fields)
    for name in [*spec.implicit_reads, *spec.implicit_writes]:
        field = _canonical_implicit_state_field(name)
        if field == "flag":
            continue
        if field not in fields:
            fields.append(field)
    if any(field not in {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", *[f"r{i}" for i in range(8, 16)], *[f"mm{i}" for i in range(8)]} for field in fields):
        return [], "implicit state includes an unsupported field"
    return fields, None


def _x87_initial_states(mnemonic: str) -> list[dict[str, Any]]:
    """Return bounded, valid physical x87 files for non-numeric phase one."""
    states: list[dict[str, Any]] = []
    for top in X87_TOPS:
        # FLD decrements TOP before installing its result. The new physical TOP
        # slot is therefore empty in the initial physical abridged tag byte.
        tag = 0xFF
        if mnemonic == "FLD":
            tag &= ~(1 << ((top + 7) & 7))
        for rotation in range(2):
            state: dict[str, Any] = {
                "x87_control": X87_CONTROL,
                "x87_status": top << 11,
                "x87_top": top,
                "x87_tag": tag,
            }
            for physical in range(8):
                state[f"x87_r{physical}"] = X87_F80_VALUES[(physical + rotation) % len(X87_F80_VALUES)]
            states.append(state)
    return states


def _initial_states(instruction: str, spec: InstructionSpec) -> tuple[list[dict[str, Any]] | None, str | None]:
    if _has_x87_state(instruction, spec.name):
        if MEMORY_RE.search(instruction):
            return None, "x87 memory operands require a typed floating-memory policy"
        return _x87_initial_states(spec.name), None
    if spec.control_flow:
        # The hardware harness places the instruction immediately before the
        # non-executable fire page. A non-negative rel offset therefore stops
        # at a mapped successor in that page; QCode stops when it enters the
        # same successor block. No target instruction is executed.
        parts = instruction.split(maxsplit=1)
        operand = parts[1].strip() if len(parts) == 2 else ""
        direct_branch = spec.name == "JMP" or spec.name in JCC_MNEMONICS
        if not direct_branch or not DIRECT_BRANCH_OFFSET_RE.fullmatch(operand):
            return None, "control-flow policy permits only bounded direct JMP/Jcc"
        offset = int(operand, 0)
        if not 0 <= offset < FIRE_PAGE_SIZE:
            return None, "direct branch target is outside the mapped fire page"
        if spec.name == "JMP":
            return [{"rip": 0}], None
        # FLAG_VALUES contains both outcomes for every ordinary Jcc condition.
        # Include RIP so Aegis serializes its stopping successor for comparison.
        return [{"flag": flag, "rip": 0} for flag in FLAG_VALUES], None
    if spec.stack_read or spec.stack_write:
        return None, "stack instructions require a dedicated stack policy"
    if any(name.lower() in {"rsi", "rdi"} for name in [*spec.implicit_reads, *spec.implicit_writes]):
        return None, "implicit string memory is not modeled"
    fixed, reason = _memory_fixed_state(instruction)
    if reason:
        return None, reason
    fields, reason = _register_fields(instruction, spec)
    if reason:
        return None, reason
    if spec.name == "EMMS":
        # EMMS has no explicit value inputs. Exercise it from a few distinct
        # active MMX files without taking the Cartesian product of all eight
        # registers; the harness resets the shared file between states.
        return [
            {field: value for field in fields}
            for value in (0, 1, (1 << 64) - 1)
        ], None
    # Match make_test_cases.py's value domains.  Flag values are varied only when
    # an instruction actually reads FLAGS; writes alone do not need a seed sweep.
    varying = [field for field in fields if field not in fixed]
    reads_flags = any(_canonical_implicit_state_field(name) == "flag" for name in spec.implicit_reads)
    effective_count = len(varying) + int(reads_flags) + int(bool(fixed))
    # Packed operations are only interesting where their lanes straddle their
    # own limits, so MMX draws lane-boundary patterns rather than the
    # arity-derived general-purpose magnitudes.
    values = (
        MMX_VALUES
        if spec.value_pool == "mmx"
        else _state_values_for_effective_operand_count(effective_count)
    )
    state_fields: list[tuple[str, tuple[int, ...]]] = [(field, values) for field in varying]
    if reads_flags:
        state_fields.append(("flag", tuple(FLAG_VALUES)))
    if fixed:
        state_fields.append(("mem0_value", values if values != MANY_OPERAND_VALUES else REG_VALUES[:3]))
    states = []
    for chosen in product(*(domain for _, domain in state_fields)):
        state = dict(fixed)
        state.update(zip((name for name, _ in state_fields), chosen, strict=True))
        states.append(state)
    return states, None


def plan_candidates(candidates: list[Candidate], metadata: InstructionDatabase) -> list[PlannedCandidate]:
    plans = []
    for candidate in candidates:
        mnemonic = _mnemonic(candidate.instruction)
        assert mnemonic is not None
        is_mmx = _has_mmx_state(candidate.instruction, mnemonic)
        is_x87 = _has_x87_state(candidate.instruction, mnemonic)
        spec = _candidate_spec(metadata, mnemonic, is_mmx, is_x87)
        reason = None
        states = None
        if mnemonic in UNSAFE_MNEMONICS:
            reason = "privileged or host-interacting instruction"
        elif is_mmx and is_x87:
            reason = "mixed MMX/x87 instruction forms require a dedicated policy"
        elif is_mmx and mnemonic not in MMX_SAFE_MNEMONICS:
            reason = "MMX mnemonic is outside the FXSAVE-bounded admission subset"
        elif is_x87 and mnemonic not in X87_SAFE_MNEMONICS:
            reason = "x87 mnemonic is outside the raw-stack admission subset"
        elif spec is None:
            reason = "no matching generator metadata"
        else:
            states, reason = _initial_states(candidate.instruction, spec)
        plans.append(PlannedCandidate(
            opcode=candidate.opcode, instruction=candidate.instruction, mnemonic=mnemonic,
            newly_covered=candidate.newly_covered, constructor_path=candidate.constructor_path,
            status="admissible" if reason is None else "rejected", reason=reason,
            initial_states=states,
        ))
    return plans


def _insert(plans: list[PlannedCandidate], metadata: InstructionDatabase, dsn: str) -> int:
    from db import insert_instruction, insert_test_case, open_db

    selected = [plan for plan in plans if plan.status == "admissible"]
    if not selected:
        return 0
    with open_db(dsn) as conn:
        existing = {
            row[0]: row[1]
            for row in conn.execute("SELECT instruction, opcode FROM test_cases")
        }
        inserted = 0
        instruction_ids: dict[str, int] = {}
        for plan in selected:
            existing_opcode = existing.get(plan.instruction)
            if existing_opcode is not None:
                if existing_opcode != plan.opcode:
                    raise ValueError(
                        f"{plan.instruction}: existing case has opcode {existing_opcode}, not {plan.opcode}"
                    )
                continue
            spec = _candidate_spec(
                metadata,
                plan.mnemonic,
                _has_mmx_state(plan.instruction, plan.mnemonic),
                _has_x87_state(plan.instruction, plan.mnemonic),
            )
            assert spec is not None
            instruction_id = instruction_ids.setdefault(
                plan.mnemonic,
                insert_instruction(conn, spec.name, spec.url, spec.undefined_flags,
                    tags=["control_flow"] if spec.control_flow else None),
            )
            assert plan.initial_states is not None
            insert_test_case(conn, plan.instruction, plan.opcode, instruction_id, plan.initial_states)
            inserted += 1
        conn.commit()
    return inserted


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan safe Binit admission of SLEIGH raw-byte candidates")
    parser.add_argument("candidates", type=Path, help="JSON emitted by binit_constructor_candidates")
    parser.add_argument("--output", type=Path, required=True, help="reviewable admission-plan JSON")
    parser.add_argument("--metadata", type=Path, default=Path(__file__).with_name("data") / "insn.json")
    parser.add_argument("--opcode", action="append", default=[], help="admit only this opcode (repeatable)")
    parser.add_argument("--insert", action="store_true", help="insert admissible planned cases into PostgreSQL")
    parser.add_argument("--dsn", default=None, help="PostgreSQL DSN (default: X86DB_DSN)")
    args = parser.parse_args()

    candidates = _load_candidates(args.candidates)
    wanted = {opcode.lower() for opcode in args.opcode}
    if wanted:
        candidates = [candidate for candidate in candidates if candidate.opcode in wanted]
        missing = wanted - {candidate.opcode for candidate in candidates}
        if missing:
            parser.error(f"opcode(s) not present in input: {', '.join(sorted(missing))}")
    plans = plan_candidates(candidates, parse_instruction_json(args.metadata))
    payload = {
        "policy": "raw-byte GPR/simple-memory, FXSAVE-bounded MMX, raw-f80 x87 stack movement, and bounded direct JMP/Jcc candidates; Aegis results are required after insertion", 
        "candidates": [asdict(plan) for plan in plans],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    admissible = sum(plan.status == "admissible" for plan in plans)
    print(f"wrote {args.output}: {admissible}/{len(plans)} candidates admissible")
    if args.insert:
        inserted = _insert(plans, parse_instruction_json(args.metadata), args.dsn)
        print(f"inserted {inserted} cases; run Aegis before using them as regressions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
