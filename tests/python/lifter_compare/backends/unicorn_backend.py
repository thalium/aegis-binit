from __future__ import annotations

from importlib import metadata
import sys
from types import ModuleType

from db import ExpectationRow
from lifter_compare.backends.base import ExecutionResult
from lifter_compare.x86_state import (
    CONTROL_FLOW_TARGET_PAGE_ADDR,
    ENTRY_ADDR,
    MASK64,
    MEM0_ADDR,
    MEM0_PAGE_ADDR,
    MEM0_SIZE,
    OUTPUT_STATE_KEYS,
    PAGE_SIZE,
    SCALAR_REGISTER_KEYS,
    mem0_bytes,
    mem0_value,
    row_uses_mem0,
)


class UnicornBackend:
    def __init__(self) -> None:
        self._unicorn: ModuleType | None = None
        self._x86_const: ModuleType | None = None
        self._import_error: str | None = None
        self._opcode_bytes: dict[str, bytes] = {}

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
            insn_bytes = self._bytes_for_opcode(opcode)
        except ValueError as exc:
            return ExecutionResult(
                outcome_class="backend_error",
                final_state=None,
                backend_error=str(exc),
            )

        unicorn = self._unicorn
        x86_const = self._x86_const
        assert unicorn is not None
        assert x86_const is not None

        try:
            emulator = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
            emulator.mem_map(ENTRY_ADDR, PAGE_SIZE)
            emulator.mem_write(ENTRY_ADDR + PAGE_SIZE - len(insn_bytes), insn_bytes)
            if CONTROL_FLOW_TARGET_PAGE_ADDR != ENTRY_ADDR:
                emulator.mem_map(CONTROL_FLOW_TARGET_PAGE_ADDR, PAGE_SIZE)
                emulator.mem_write(CONTROL_FLOW_TARGET_PAGE_ADDR, b"\x90" * PAGE_SIZE)
            if row_uses_mem0(row):
                emulator.mem_map(MEM0_PAGE_ADDR & ~(PAGE_SIZE - 1), PAGE_SIZE)
                emulator.mem_write(
                    MEM0_ADDR,
                    mem0_bytes(row.initial_state.get("mem0_value", 0)),
                )

            for register_name in SCALAR_REGISTER_KEYS:
                if register_name not in row.initial_state:
                    continue
                value = row.initial_state[register_name] & MASK64
                emulator.reg_write(_register_id(x86_const, register_name), value)

            emulator.reg_write(
                x86_const.UC_X86_REG_RFLAGS,
                row.initial_state.get("flag", 0) & MASK64,
            )

            start_addr = ENTRY_ADDR + PAGE_SIZE - len(insn_bytes)
            emulator.reg_write(x86_const.UC_X86_REG_RIP, start_addr)
            emulator.emu_start(start_addr, start_addr + len(insn_bytes), count=1)

            final_state = {
                key: emulator.reg_read(_register_id(x86_const, key)) & MASK64
                for key in OUTPUT_STATE_KEYS
                if key not in {"flag", "mem0_value"}
            }
            final_state["flag"] = (
                emulator.reg_read(x86_const.UC_X86_REG_RFLAGS) & MASK64
            )
            if row_uses_mem0(row):
                final_state["mem0_value"] = mem0_value(
                    emulator.mem_read(MEM0_ADDR, MEM0_SIZE)
                )

            return ExecutionResult(
                outcome_class="normal",
                final_state=final_state,
            )
        except unicorn.UcError as exc:
            return ExecutionResult(
                outcome_class="exception",
                final_state=None,
                exception_detail=type(exc).__name__,
            )

    def _load_dependencies(self) -> str | None:
        if self._import_error is not None:
            return self._import_error
        if self._unicorn is not None and self._x86_const is not None:
            return None
        try:
            import unicorn
            import unicorn.x86_const as x86_const
        except Exception as exc:
            self._import_error = self._format_dependency_error(exc)
            return self._import_error

        self._unicorn = unicorn
        self._x86_const = x86_const
        return None

    def _format_dependency_error(self, exc: Exception) -> str:
        version = self._installed_version()
        return (
            "unicorn could not initialize before any instruction executed. "
            f"{type(exc).__name__}: {exc}. "
            f"Detected versions: python={sys.version.split()[0]}, unicorn={version}. "
            "Fix the local unicorn dependency stack and rerun."
        )

    @staticmethod
    def _installed_version() -> str:
        try:
            return metadata.version("unicorn")
        except metadata.PackageNotFoundError:
            return "not-installed"
        except Exception as exc:  # pragma: no cover - defensive
            return f"unknown({type(exc).__name__})"

    def _bytes_for_opcode(self, opcode: str) -> bytes:
        if opcode not in self._opcode_bytes:
            try:
                self._opcode_bytes[opcode] = bytes.fromhex(opcode)
            except ValueError as exc:
                raise ValueError(f"invalid opcode hex for test case: {opcode}") from exc
        return self._opcode_bytes[opcode]


def _register_id(x86_const: ModuleType, name: str) -> int:
    return getattr(x86_const, f"UC_X86_REG_{name.upper()}")
