from __future__ import annotations

import io
from importlib import metadata
import logging
import sys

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


class AngrBackend:
    def __init__(self) -> None:
        self._angr = None
        self._claripy = None
        self._import_error: str | None = None
        self._projects: dict[str, tuple[object, int]] = {}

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
            project, instruction_addr = self._project_for_opcode(opcode)
        except ValueError as exc:
            return ExecutionResult(
                outcome_class="backend_error",
                final_state=None,
                backend_error=str(exc),
            )

        angr = self._angr
        claripy = self._claripy
        assert angr is not None
        assert claripy is not None

        try:
            state = project.factory.blank_state(addr=instruction_addr)
            for register_name in SCALAR_REGISTER_KEYS:
                if register_name not in row.initial_state:
                    continue
                value = row.initial_state[register_name] & MASK64
                setattr(state.regs, register_name, claripy.BVV(value, 64))

            state.regs.rflags = claripy.BVV(
                row.initial_state.get("flag", 0) & MASK64, 64
            )
            state.regs.rip = instruction_addr
            if "rsp" not in row.initial_state:
                state.regs.rsp = STACK_ADDR
            if row_uses_mem0(row):
                state.memory.store(
                    MEM0_ADDR,
                    claripy.BVV(mem0_bytes(row.initial_state.get("mem0_value", 0))),
                )

            simgr = project.factory.simulation_manager(state)
            simgr.step(num_inst=1)

            if simgr.errored and not self._successor_states(simgr):
                return ExecutionResult(
                    outcome_class="exception",
                    final_state=None,
                    exception_detail=type(simgr.errored[0].error).__name__,
                )

            candidates = self._successor_states(simgr)
            if len(candidates) != 1:
                return ExecutionResult(
                    outcome_class="backend_error",
                    final_state=None,
                    backend_error=(
                        "expected exactly one successor after one instruction, "
                        f"found {len(candidates)}"
                    ),
                )

            next_state = candidates[0]
            final_state = {
                key: self._eval_or_zero(next_state, getattr(next_state.regs, key))
                for key in OUTPUT_STATE_KEYS
                if key not in {"flag", "mem0_value"}
            }
            final_state["flag"] = self._eval_or_zero(next_state, next_state.regs.rflags)
            if row_uses_mem0(row):
                final_state["mem0_value"] = mem0_value(
                    next_state.solver.eval(
                        next_state.memory.load(MEM0_ADDR, MEM0_SIZE),
                        cast_to=bytes,
                    )
                )

            return ExecutionResult(
                outcome_class="normal",
                final_state=final_state,
            )
        except Exception as exc:  # pragma: no cover - exercised only with angr installed
            return ExecutionResult(
                outcome_class="exception",
                final_state=None,
                exception_detail=type(exc).__name__,
            )

    def _load_dependencies(self) -> str | None:
        if self._import_error is not None:
            return self._import_error
        if self._angr is not None and self._claripy is not None:
            return None
        try:
            import angr
            import claripy
        except Exception as exc:
            self._import_error = self._format_dependency_error(exc)
            return self._import_error

        logging.disable(logging.CRITICAL)
        self._angr = angr
        self._claripy = claripy
        return None

    def _format_dependency_error(self, exc: Exception) -> str:
        versions = self._installed_versions()
        version_summary = ", ".join(
            [
                f"python={sys.version.split()[0]}",
                *(f"{name}={version}" for name, version in versions.items()),
            ]
        )
        detail = f"{type(exc).__name__}: {exc}"

        if "CLexer" in str(exc) and "filename" in str(exc):
            return (
                "angr could not initialize before any instruction executed. "
                f"{detail}. "
                f"Detected versions: {version_summary}. "
                "This usually means the installed pycparser version is incompatible "
                "with the angr/pyvex stack in this environment. Try pinning "
                "`pycparser<3` or otherwise aligning the angr, pyvex, cffi, and "
                "pycparser versions, then rerun."
            )

        return (
            "angr could not initialize before any instruction executed. "
            f"{detail}. "
            f"Detected versions: {version_summary}. "
            "Fix the local angr dependency stack and rerun."
        )

    @staticmethod
    def _installed_versions() -> dict[str, str]:
        package_names = ("angr", "pyvex", "claripy", "cffi", "pycparser")
        versions: dict[str, str] = {}
        for name in package_names:
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = "not-installed"
            except Exception as exc:  # pragma: no cover - defensive
                versions[name] = f"unknown({type(exc).__name__})"
        return versions

    def _project_for_opcode(self, opcode: str):
        if opcode not in self._projects:
            try:
                insn_bytes = bytes.fromhex(opcode)
            except ValueError as exc:
                raise ValueError(f"invalid opcode hex for test case: {opcode}") from exc

            angr = self._angr
            assert angr is not None
            instruction_addr = ENTRY_ADDR + PAGE_SIZE - len(insn_bytes)
            self._projects[opcode] = angr.Project(
                io.BytesIO(insn_bytes),
                arch="amd64",
                main_opts={
                    "backend": "blob",
                    "base_addr": instruction_addr,
                    "entry_point": instruction_addr,
                },
                auto_load_libs=False,
            ), instruction_addr
        return self._projects[opcode]

    @staticmethod
    def _successor_states(simgr) -> list[object]:
        return list(simgr.active) + list(simgr.deadended) + list(simgr.unconstrained)

    @staticmethod
    def _eval_or_zero(state, expr) -> int:
        if expr is None:
            return 0
        if state.solver.symbolic(expr):
            return 0
        return int(state.solver.eval(expr))
