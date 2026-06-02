from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
import sys

from db import ExpectationRow
from lifter_compare.backends.base import ExecutionResult
from lifter_compare.comparison import STATUS_FLAG_BITS
from lifter_compare.x86_state import (
    ENTRY_ADDR,
    MASK64,
    MEM0_ADDR,
    OUTPUT_STATE_KEYS,
    PAGE_SIZE,
    SCALAR_REGISTER_KEYS,
    row_uses_mem0,
)
FLAG_REGISTER_NAMES = {
    "CF": "cf",
    "PF": "pf",
    "AF": "af",
    "ZF": "zf",
    "SF": "nf",
    "OF": "of",
}
REGISTER_OBJECT_NAMES = {
    "rax": "RAX",
    "rbx": "RBX",
    "rcx": "RCX",
    "rdx": "RDX",
    "r8": "R8",
    "r9": "R9",
    "rbp": "RBP",
    "rsp": "RSP",
}


@dataclass(frozen=True)
class _OpcodeContext:
    machine: object
    lifter: object
    ircfg: object
    instruction_addr: int


class MiasmBackend:
    def __init__(self) -> None:
        self._Machine = None
        self._LocationDB = None
        self._ExprInt = None
        self._ExprMem = None
        self._SymbolicExecutionEngine = None
        self._import_error: str | None = None
        self._contexts: dict[str, _OpcodeContext] = {}

    def supports_case(self, row: ExpectationRow) -> bool:
        return bool(row.opcode)

    def run_case(self, row: ExpectationRow) -> ExecutionResult:
        dependency_error = self._load_dependencies()
        if dependency_error is not None:
            return ExecutionResult(
                outcome_class="backend_error",
                final_state=None,
                backend_error=dependency_error,
            )

        opcode = row.opcode.strip()
        try:
            context = self._context_for_opcode(opcode)
        except ValueError as exc:
            return ExecutionResult(
                outcome_class="backend_error",
                final_state=None,
                backend_error=str(exc),
            )
        except Exception as exc:
            return ExecutionResult(
                outcome_class="backend_error",
                final_state=None,
                backend_error=f"miasm could not lift opcode {opcode}: {type(exc).__name__}: {exc}",
            )

        try:
            engine = self._SymbolicExecutionEngine(
                context.lifter,
                state=self._initial_state(context.machine, row, context.instruction_addr),
            )
            engine.run_at(context.ircfg, context.instruction_addr)
            final_state = {
                key: self._eval_register(engine, context.machine, key)
                for key in OUTPUT_STATE_KEYS
                if key not in {"flag", "mem0_value"}
            }
            final_state["flag"] = self._eval_status_flags(engine, context.machine)
            if row_uses_mem0(row):
                final_state["mem0_value"] = self._eval_mem0(engine)
            return ExecutionResult(
                outcome_class="normal",
                final_state=final_state,
            )
        except Exception as exc:
            return ExecutionResult(
                outcome_class="exception",
                final_state=None,
                exception_detail=type(exc).__name__,
            )

    def _load_dependencies(self) -> str | None:
        if self._import_error is not None:
            return self._import_error
        if (
            self._Machine is not None
            and self._LocationDB is not None
            and self._ExprInt is not None
            and self._ExprMem is not None
            and self._SymbolicExecutionEngine is not None
        ):
            return None
        try:
            from miasm.analysis.machine import Machine
            from miasm.core.locationdb import LocationDB
            from miasm.expression.expression import ExprInt, ExprMem
            from miasm.ir.symbexec import SymbolicExecutionEngine
        except Exception as exc:
            self._import_error = self._format_dependency_error(exc)
            return self._import_error

        self._Machine = Machine
        self._LocationDB = LocationDB
        self._ExprInt = ExprInt
        self._ExprMem = ExprMem
        self._SymbolicExecutionEngine = SymbolicExecutionEngine
        return None

    def _format_dependency_error(self, exc: Exception) -> str:
        return (
            "miasm could not initialize before any instruction executed. "
            f"{type(exc).__name__}: {exc}. "
            f"Detected versions: python={sys.version.split()[0]}, miasm={self._installed_version()}. "
            "Install a working Miasm environment and rerun."
        )

    @staticmethod
    def _installed_version() -> str:
        try:
            return metadata.version("miasm")
        except metadata.PackageNotFoundError:
            return "not-installed"
        except Exception as exc:  # pragma: no cover - defensive
            return f"unknown({type(exc).__name__})"

    def _context_for_opcode(self, opcode: str) -> _OpcodeContext:
        if opcode not in self._contexts:
            try:
                insn_bytes = bytes.fromhex(opcode)
            except ValueError as exc:
                raise ValueError(f"invalid opcode hex for test case: {opcode}") from exc

            instruction_addr = ENTRY_ADDR + PAGE_SIZE - len(insn_bytes)
            machine = self._Machine("x86_64")
            loc_db = self._LocationDB()
            lifter = machine.lifter_model_call(loc_db)
            ircfg = lifter.new_ircfg()
            instr = machine.mn.dis(insn_bytes, 64)
            instr.offset = instruction_addr
            lifter.add_instr_to_ircfg(instr, ircfg)
            self._contexts[opcode] = _OpcodeContext(
                machine=machine,
                lifter=lifter,
                ircfg=ircfg,
                instruction_addr=instruction_addr,
            )
        return self._contexts[opcode]

    def _initial_state(self, machine, row: ExpectationRow, instruction_addr: int) -> dict[object, object]:
        ExprInt = self._ExprInt
        ExprMem = self._ExprMem
        assert ExprInt is not None
        assert ExprMem is not None

        regs = machine.mn.regs
        state: dict[object, object] = {}

        for register_name in SCALAR_REGISTER_KEYS:
            if register_name not in row.initial_state:
                continue
            register = getattr(regs, REGISTER_OBJECT_NAMES[register_name])
            value = row.initial_state[register_name] & MASK64
            state[register] = ExprInt(value, register.size)

        state[regs.RIP] = ExprInt(instruction_addr, 64)

        for flag_name, register_name in FLAG_REGISTER_NAMES.items():
            register = getattr(regs, register_name)
            bit = STATUS_FLAG_BITS[flag_name]
            value = 1 if row.initial_state.get("flag", 0) & (1 << bit) else 0
            state[register] = ExprInt(value, register.size)
        if row_uses_mem0(row):
            state[ExprMem(ExprInt(MEM0_ADDR, 64), 64)] = ExprInt(
                row.initial_state.get("mem0_value", 0) & MASK64,
                64,
            )

        return state

    def _eval_register(self, engine, machine, register_name: str) -> int:
        register = getattr(machine.mn.regs, REGISTER_OBJECT_NAMES[register_name])
        return self._eval_expr_int(engine.eval_expr(register)) & MASK64

    def _eval_status_flags(self, engine, machine) -> int:
        value = 0
        for flag_name, register_name in FLAG_REGISTER_NAMES.items():
            bit_value = self._eval_expr_int(
                engine.eval_expr(getattr(machine.mn.regs, register_name))
            )
            if bit_value & 1:
                value |= 1 << STATUS_FLAG_BITS[flag_name]
        return value & MASK64

    def _eval_mem0(self, engine) -> int:
        ExprInt = self._ExprInt
        ExprMem = self._ExprMem
        assert ExprInt is not None
        assert ExprMem is not None
        return self._eval_expr_int(
            engine.eval_expr(ExprMem(ExprInt(MEM0_ADDR, 64), 64))
        )

    @staticmethod
    def _eval_expr_int(expr) -> int:
        if expr is None:
            return 0
        try:
            if hasattr(expr, "is_int") and not expr.is_int():
                return 0
            return int(expr)
        except Exception:
            return 0
