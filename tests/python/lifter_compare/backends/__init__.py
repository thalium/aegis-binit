from __future__ import annotations

from lifter_compare.backends.base import ExecutionResult, ToolBackend


def available_backend_names() -> tuple[str, ...]:
    return ("angr", "miasm", "radare2", "triton", "unicorn")


def create_backend(name: str) -> ToolBackend:
    if name == "angr":
        from lifter_compare.backends.angr_backend import AngrBackend

        return AngrBackend()
    if name == "miasm":
        from lifter_compare.backends.miasm_backend import MiasmBackend

        return MiasmBackend()
    if name == "radare2":
        from lifter_compare.backends.radare2_backend import Radare2Backend

        return Radare2Backend()
    if name == "triton":
        from lifter_compare.backends.triton_backend import TritonBackend

        return TritonBackend()
    if name == "unicorn":
        from lifter_compare.backends.unicorn_backend import UnicornBackend

        return UnicornBackend()
    raise ValueError(f"unsupported backend: {name}")


__all__ = [
    "ExecutionResult",
    "ToolBackend",
    "available_backend_names",
    "create_backend",
]
