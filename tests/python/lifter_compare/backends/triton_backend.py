from __future__ import annotations

from importlib import metadata
import sys
from types import ModuleType

from db import ExpectationRow
from lifter_compare.backends.base import ExecutionResult
from lifter_compare.x86_state import (
    ENTRY_ADDR,
    MASK64,
    MEM0_ADDR,
    MEM0_SIZE,
    OUTPUT_STATE_KEYS,
    PAGE_SIZE,
    SCALAR_REGISTER_KEYS,
    STACK_ADDR,
    mem0_bytes,
    mem0_value,
    row_uses_mem0,
)

MASK32 = (1 << 32) - 1


class TritonBackend:
    def __init__(self) -> None:
        self._TritonContext = None
        self._ARCH = None
        self._EXCEPTION = None
        self._Instruction = None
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

        TritonContext = self._TritonContext
        ARCH = self._ARCH
        EXCEPTION = self._EXCEPTION
        Instruction = self._Instruction
        assert TritonContext is not None
        assert ARCH is not None
        assert EXCEPTION is not None
        assert Instruction is not None

        try:
            instruction_addr = ENTRY_ADDR + PAGE_SIZE - len(insn_bytes)
            context = TritonContext(ARCH.X86_64)
            self._seed_context(context, row, instruction_addr)

            instruction = Instruction(instruction_addr, insn_bytes)
            status = context.processing(instruction)
            if status != EXCEPTION.NO_FAULT:
                return ExecutionResult(
                    outcome_class="exception",
                    final_state=None,
                    exception_detail=self._exception_name(EXCEPTION, status),
                )

            final_state = {
                key: context.getConcreteRegisterValue(getattr(context.registers, key))
                & MASK64
                for key in OUTPUT_STATE_KEYS
                if key not in {"flag", "mem0_value"}
            }
            final_state["flag"] = (
                context.getConcreteRegisterValue(context.registers.eflags) & MASK64
            )
            if row_uses_mem0(row):
                final_state["mem0_value"] = mem0_value(
                    context.getConcreteMemoryAreaValue(MEM0_ADDR, MEM0_SIZE)
                )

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
            self._TritonContext is not None
            and self._ARCH is not None
            and self._EXCEPTION is not None
            and self._Instruction is not None
        ):
            return None
        try:
            from triton import ARCH, EXCEPTION, Instruction, TritonContext
            import triton

            print(f"Successfully imported Triton from {triton.__file__}")
        except Exception as exc:
            self._import_error = self._format_dependency_error(exc)
            return self._import_error

        self._TritonContext = TritonContext
        self._ARCH = ARCH
        self._EXCEPTION = EXCEPTION
        self._Instruction = Instruction
        return None

    def _format_dependency_error(self, exc: Exception) -> str:
        versions = self._installed_versions()
        version_summary = ", ".join(
            [
                f"python={sys.version.split()[0]}",
                *(f"{name}={version}" for name, version in versions.items()),
            ]
        )
        return (
            "triton could not initialize before any instruction executed. "
            f"{type(exc).__name__}: {exc}. "
            f"Detected versions: {version_summary}. "
            "Install the Triton dynamic binary analysis package "
            "`triton-library` and rerun."
        )

    @staticmethod
    def _installed_versions() -> dict[str, str]:
        package_names = ("triton-library", "triton")
        versions: dict[str, str] = {}
        for name in package_names:
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = "not-installed"
            except Exception as exc:  # pragma: no cover - defensive
                versions[name] = f"unknown({type(exc).__name__})"
        return versions

    def _bytes_for_opcode(self, opcode: str) -> bytes:
        if opcode not in self._opcode_bytes:
            try:
                self._opcode_bytes[opcode] = bytes.fromhex(opcode)
            except ValueError as exc:
                raise ValueError(f"invalid opcode hex for test case: {opcode}") from exc
        return self._opcode_bytes[opcode]

    @staticmethod
    def _seed_context(context, row: ExpectationRow, instruction_addr: int) -> None:
        for register_name in SCALAR_REGISTER_KEYS:
            if register_name not in row.initial_state:
                continue
            value = row.initial_state[register_name] & MASK64
            context.setConcreteRegisterValue(
                getattr(context.registers, register_name),
                value,
            )

        context.setConcreteRegisterValue(
            context.registers.eflags,
            row.initial_state.get("flag", 0) & MASK32,
        )
        context.setConcreteRegisterValue(context.registers.rip, instruction_addr)
        if "rsp" not in row.initial_state:
            context.setConcreteRegisterValue(context.registers.rsp, STACK_ADDR)
        if row_uses_mem0(row):
            context.setConcreteMemoryAreaValue(
                MEM0_ADDR,
                mem0_bytes(row.initial_state.get("mem0_value", 0)),
            )

    @staticmethod
    def _exception_name(EXCEPTION: ModuleType, status) -> str:
        for name in dir(EXCEPTION):
            if name.startswith("_"):
                continue
            if getattr(EXCEPTION, name) == status:
                return name
        return str(status)
