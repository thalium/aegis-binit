from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from db import ExpectationRow


OutcomeClass = Literal["normal", "exception", "backend_error"]


@dataclass(frozen=True)
class ExecutionResult:
    outcome_class: OutcomeClass
    final_state: dict[str, int] | None
    exception_detail: str | None = None
    backend_error: str | None = None


class ToolBackend(Protocol):
    def supports_case(self, row: ExpectationRow) -> bool:
        ...

    def run_case(self, row: ExpectationRow) -> ExecutionResult:
        ...
