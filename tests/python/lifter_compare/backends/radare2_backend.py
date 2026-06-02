from __future__ import annotations

from importlib import metadata
import sys
import tempfile
from types import ModuleType

from db import ExpectationRow
from lifter_compare.backends.base import ExecutionResult
from lifter_compare.comparison import STATUS_FLAG_BITS
from lifter_compare.x86_state import (
    ENTRY_ADDR,
    MASK64,
    MEM0_ADDR,
    MEM0_PAGE_ADDR,
    MEM0_SIZE,
    OUTPUT_STATE_KEYS,
    PAGE_SIZE,
    SCALAR_REGISTER_KEYS,
    STACK_ADDR,
    mem0_bytes,
    mem0_value,
    row_uses_mem0,
)

R2_FLAGS = ("-2", "-a", "x86", "-b", "64", "-m", hex(ENTRY_ADDR))


class Radare2Backend:
    def __init__(self) -> None:
        self._r2pipe: ModuleType | None = None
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

        r2pipe = self._r2pipe
        assert r2pipe is not None

        try:
            with tempfile.NamedTemporaryFile(suffix=".bin") as blob:
                blob.write(insn_bytes)
                blob.flush()

                r2 = r2pipe.open(blob.name, flags=list(R2_FLAGS))
                try:
                    return self._run_esil(r2, row)
                finally:
                    r2.quit()
        except FileNotFoundError as exc:
            return ExecutionResult(
                outcome_class="backend_error",
                final_state=None,
                backend_error=self._format_radare2_error(exc),
            )
        except Exception as exc:
            return ExecutionResult(
                outcome_class="exception",
                final_state=None,
                exception_detail=type(exc).__name__,
            )

    def _run_esil(self, r2, row: ExpectationRow) -> ExecutionResult:
        r2.cmd("e asm.arch=x86")
        r2.cmd("e asm.bits=64")
        r2.cmd(f"s {hex(ENTRY_ADDR)}")

        op_info = r2.cmdj("aoj 1") or []
        if not op_info:
            return ExecutionResult(
                outcome_class="backend_error",
                final_state=None,
                backend_error="radare2 did not decode one instruction at entry",
            )

        op_type = str(op_info[0].get("type", ""))
        if op_type in {"ill", "invalid", "trap"}:
            return ExecutionResult(
                outcome_class="exception",
                final_state=None,
                exception_detail=op_type,
            )

        r2.cmd("aei")
        r2.cmd(f"aeim {hex(STACK_ADDR)} {hex(PAGE_SIZE)} stack")
        if row_uses_mem0(row):
            r2.cmd(f"aeim {hex(MEM0_PAGE_ADDR)} {hex(PAGE_SIZE)} mem0")
            r2.cmd(
                f"wx {mem0_bytes(row.initial_state.get('mem0_value', 0)).hex()} "
                f"@ {hex(MEM0_ADDR)}"
            )
        r2.cmd("aeip")

        for register_name in SCALAR_REGISTER_KEYS:
            if register_name not in row.initial_state:
                continue
            value = row.initial_state[register_name] & MASK64
            _set_register(r2, register_name, value)

        flag_value = row.initial_state.get("flag", 0) & MASK64
        _set_register(r2, "rflags", flag_value)
        _set_register(r2, "eflags", flag_value)
        _set_register(r2, "rip", ENTRY_ADDR)
        if "rsp" not in row.initial_state:
            _set_register(r2, "rsp", STACK_ADDR)

        r2.cmd("aes")
        registers = r2.cmdj("aerj") or {}
        final_state = {
            key: _read_register(registers, key) & MASK64
            for key in OUTPUT_STATE_KEYS
            if key not in {"flag", "mem0_value"}
        }
        final_state["flag"] = _read_flags(registers) & MASK64
        if row_uses_mem0(row):
            memory_words = r2.cmdj(f"pxqj {MEM0_SIZE} @ {hex(MEM0_ADDR)}") or []
            if memory_words:
                final_state["mem0_value"] = int(memory_words[0]) & MASK64
            else:
                final_state["mem0_value"] = mem0_value(
                    bytes.fromhex(r2.cmd(f"p8 {MEM0_SIZE} @ {hex(MEM0_ADDR)}").strip())
                )

        return ExecutionResult(
            outcome_class="normal",
            final_state=final_state,
        )

    def _load_dependencies(self) -> str | None:
        if self._import_error is not None:
            return self._import_error
        if self._r2pipe is not None:
            return None
        try:
            import r2pipe
        except Exception as exc:
            self._import_error = self._format_dependency_error(exc)
            return self._import_error

        self._r2pipe = r2pipe
        return None

    def _format_dependency_error(self, exc: Exception) -> str:
        version = self._installed_version()
        return (
            "r2pipe could not initialize before any instruction executed. "
            f"{type(exc).__name__}: {exc}. "
            f"Detected versions: python={sys.version.split()[0]}, r2pipe={version}. "
            "Install the r2pipe Python package and rerun."
        )

    def _format_radare2_error(self, exc: Exception) -> str:
        return (
            "radare2 could not initialize before any instruction executed. "
            f"{type(exc).__name__}: {exc}. "
            f"Detected versions: python={sys.version.split()[0]}, "
            f"r2pipe={self._installed_version()}. "
            "Install the radare2 binary and ensure `radare2` is on PATH, then rerun."
        )

    @staticmethod
    def _installed_version() -> str:
        try:
            return metadata.version("r2pipe")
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


def _set_register(r2, name: str, value: int) -> None:
    r2.cmd(f"aer {name}={hex(value & MASK64)}")


def _read_register(registers: dict[str, int], name: str) -> int:
    return int(registers.get(name, 0))


def _read_flags(registers: dict[str, int]) -> int:
    for name in ("rflags", "eflags", "flags"):
        if name in registers:
            return int(registers[name])

    value = 0
    for flag_name, bit in STATUS_FLAG_BITS.items():
        if registers.get(flag_name.lower(), 0):
            value |= 1 << bit
    return value
