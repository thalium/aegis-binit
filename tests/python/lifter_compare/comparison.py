from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

from db import ExpectationRow
from lifter_compare.backends.base import ExecutionResult
from lifter_compare.x86_state import INPUT_STATE_KEYS, OUTPUT_STATE_KEYS, REGISTER_BITS

STATUS_FLAG_BITS = {
    "CF": 0,
    "PF": 2,
    "AF": 4,
    "ZF": 6,
    "SF": 7,
    "OF": 11,
}
STATUS_FLAG_NAMES = tuple(STATUS_FLAG_BITS)
CSV_FIELDNAMES = [
    "tool",
    "test_case_id",
    "state_index",
    "instruction",
    "opcode",
    "initial_state_json",
    "expected_outcome",
    "actual_outcome",
    "expected_exception",
    "actual_exception",
    "expected_state_json",
    "actual_state_json",
    "diff_json",
    "ignored_flags",
    "mismatch_reason",
]


@dataclass(frozen=True)
class ComparisonResult:
    matches: bool
    mismatch_reason: str | None
    diff: dict[str, object]
    ignored_flags: list[str]
    expected_outcome: str
    actual_outcome: str
    expected_exception: str | None
    actual_exception: str | None
    exception_detail_mismatch: bool = False


@dataclass
class RunStats:
    rows_processed: int = 0
    mismatches_written: int = 0
    expected_exceptions_seen: int = 0
    backend_errors: int = 0
    rows_skipped_after_failure: int = 0
    started_at: float = field(default_factory=perf_counter)

    @property
    def elapsed_seconds(self) -> float:
        return perf_counter() - self.started_at


def build_dataset_where_clause(
    dataset: str,
    *,
    instruction_like: str | None = None,
    test_case_ids: Sequence[int] | None = None,
) -> tuple[str, list[object]]:
    conditions = ["TRUE"]
    params: list[object] = []

    if dataset != "scalar":
        raise ValueError(f"unsupported dataset: {dataset}")

    conditions.append(
        """NOT EXISTS (
            SELECT 1
            FROM instruction_tags dataset_it
            WHERE dataset_it.instruction_id = tc.instruction_id
              AND dataset_it.tag = %s
        )"""
    )
    params.append("avx")

    if instruction_like:
        pattern = f"%{instruction_like}%"
        conditions.append("(tc.instruction ILIKE %s OR tc.opcode ILIKE %s)")
        params.extend([pattern, pattern])

    if test_case_ids:
        conditions.append("tc.id = ANY(%s)")
        params.append(list(test_case_ids))

    return " AND ".join(conditions), params


def validate_scalar_row(row: ExpectationRow) -> str | None:
    bad_initial = sorted(set(row.initial_state) - set(INPUT_STATE_KEYS))
    if bad_initial:
        return f"unsupported initial_state keys: {', '.join(bad_initial)}"

    expected_outcome = expected_outcome_class(row)
    if expected_outcome == "exception":
        if row.expected_final_state is not None:
            return "exception rows must not have expected_final_state"
        return None

    if row.expected_final_state is None:
        return "normal rows must have expected_final_state"

    bad_final = sorted(set(row.expected_final_state) - set(OUTPUT_STATE_KEYS))
    if bad_final:
        return f"unsupported expected_final_state keys: {', '.join(bad_final)}"

    return None


def expected_outcome_class(row: ExpectationRow) -> str:
    return "exception" if row.expected_exception_kind else "normal"


def compare_execution(
    row: ExpectationRow,
    actual: ExecutionResult,
) -> ComparisonResult:
    ignored_flags = sorted(
        flag for flag in row.undefined_flags if flag in STATUS_FLAG_NAMES
    )
    expected_outcome = expected_outcome_class(row)
    actual_outcome = actual.outcome_class

    if expected_outcome != actual_outcome:
        diff = {
            "expected_outcome": expected_outcome,
            "actual_outcome": actual_outcome,
        }
        if actual.backend_error:
            diff["backend_error"] = actual.backend_error
        return ComparisonResult(
            matches=False,
            mismatch_reason="outcome_mismatch",
            diff=diff,
            ignored_flags=ignored_flags,
            expected_outcome=expected_outcome,
            actual_outcome=actual_outcome,
            expected_exception=row.expected_exception_kind,
            actual_exception=actual.exception_detail,
        )

    if actual_outcome == "backend_error":
        return ComparisonResult(
            matches=False,
            mismatch_reason="backend_error",
            diff={"backend_error": actual.backend_error or "unknown backend error"},
            ignored_flags=ignored_flags,
            expected_outcome=expected_outcome,
            actual_outcome=actual_outcome,
            expected_exception=row.expected_exception_kind,
            actual_exception=actual.exception_detail,
        )

    if expected_outcome == "exception":
        return ComparisonResult(
            matches=True,
            mismatch_reason=None,
            diff={},
            ignored_flags=ignored_flags,
            expected_outcome=expected_outcome,
            actual_outcome=actual_outcome,
            expected_exception=row.expected_exception_kind,
            actual_exception=actual.exception_detail,
            exception_detail_mismatch=(
                row.expected_exception_kind != actual.exception_detail
            ),
        )

    if row.expected_final_state is None:
        return ComparisonResult(
            matches=False,
            mismatch_reason="missing_expected_state",
            diff={"expected_final_state": None},
            ignored_flags=ignored_flags,
            expected_outcome=expected_outcome,
            actual_outcome=actual_outcome,
            expected_exception=row.expected_exception_kind,
            actual_exception=actual.exception_detail,
        )

    if actual.final_state is None:
        return ComparisonResult(
            matches=False,
            mismatch_reason="missing_actual_state",
            diff={"actual_final_state": None},
            ignored_flags=ignored_flags,
            expected_outcome=expected_outcome,
            actual_outcome=actual_outcome,
            expected_exception=row.expected_exception_kind,
            actual_exception=actual.exception_detail,
        )

    diff: dict[str, object] = {}
    for key in sorted(row.expected_final_state):
        expected_value = row.expected_final_state[key]
        actual_value = actual.final_state.get(key)
        if actual_value is None:
            diff[key] = {"expected": to_hex(expected_value, key), "actual": None}
            continue

        if key == "flag":
            expected_flags = normalize_status_flags(expected_value, ignored_flags)
            actual_flags = normalize_status_flags(actual_value, ignored_flags)
            if expected_flags != actual_flags:
                diff[key] = format_flag_bit_diffs(expected_flags, actual_flags)
            continue

        expected_masked = mask_value(key, expected_value)
        actual_masked = mask_value(key, actual_value)
        if expected_masked != actual_masked:
            diff[key] = {
                "expected": to_hex(expected_masked, key),
                "actual": to_hex(actual_masked, key),
            }

    return ComparisonResult(
        matches=not diff,
        mismatch_reason=None if not diff else "state_mismatch",
        diff=diff,
        ignored_flags=ignored_flags,
        expected_outcome=expected_outcome,
        actual_outcome=actual_outcome,
        expected_exception=row.expected_exception_kind,
        actual_exception=actual.exception_detail,
    )


def normalize_status_flags(value: int, ignored_flags: Iterable[str]) -> int:
    mask = 0
    ignored = set(ignored_flags)
    for flag_name, bit in STATUS_FLAG_BITS.items():
        if flag_name in ignored:
            continue
        mask |= 1 << bit
    return value & mask


def mask_value(key: str, value: int) -> int:
    bits = REGISTER_BITS[key]
    return value & ((1 << bits) - 1)


def to_hex(value: int, key: str = "rax") -> str:
    return hex(mask_value(key, value))


def format_flag_bits(value: int) -> dict[str, int]:
    return {
        flag_name: 1 if value & (1 << bit) else 0
        for flag_name, bit in sorted(STATUS_FLAG_BITS.items())
    }


def format_flag_bit_diffs(
    expected_value: int, actual_value: int
) -> dict[str, dict[str, int]]:
    diff: dict[str, dict[str, int]] = {}
    for flag_name, bit in sorted(STATUS_FLAG_BITS.items()):
        expected_bit = 1 if expected_value & (1 << bit) else 0
        actual_bit = 1 if actual_value & (1 << bit) else 0
        if expected_bit == actual_bit:
            continue
        diff[flag_name] = {"expected": expected_bit, "actual": actual_bit}
    return diff


def normalize_state_for_json(
    state: dict[str, int] | None,
    *,
    allowed_keys: Sequence[str],
) -> dict[str, object] | None:
    if state is None:
        return None
    normalized: dict[str, object] = {}
    for key in sorted(k for k in state if k in allowed_keys):
        if key == "flag":
            normalized[key] = format_flag_bits(state[key])
        else:
            normalized[key] = to_hex(state[key], key)
    return normalized


def format_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def mismatch_csv_row(
    *,
    tool: str,
    row: ExpectationRow,
    actual: ExecutionResult,
    comparison: ComparisonResult,
) -> dict[str, str]:
    return {
        "tool": tool,
        "test_case_id": str(row.test_case_id),
        "state_index": str(row.state_index),
        "instruction": row.instruction,
        "opcode": row.opcode,
        "initial_state_json": format_json(
            normalize_state_for_json(row.initial_state, allowed_keys=INPUT_STATE_KEYS)
        ),
        "expected_outcome": comparison.expected_outcome,
        "actual_outcome": comparison.actual_outcome,
        "expected_exception": row.expected_exception_kind or "",
        "actual_exception": actual.exception_detail or "",
        "expected_state_json": format_json(
            normalize_state_for_json(
                row.expected_final_state,
                allowed_keys=OUTPUT_STATE_KEYS,
            )
        ),
        "actual_state_json": format_json(
            normalize_state_for_json(actual.final_state, allowed_keys=OUTPUT_STATE_KEYS)
        ),
        "diff_json": format_json(_normalize_diff_for_json(comparison.diff)),
        "ignored_flags": ",".join(comparison.ignored_flags),
        "mismatch_reason": comparison.mismatch_reason or "",
    }


def open_mismatch_writer(output_path: str | Path) -> tuple[object, csv.DictWriter]:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
    writer.writeheader()
    return handle, writer


def backend_error_result(reason: str) -> ExecutionResult:
    return ExecutionResult(
        outcome_class="backend_error",
        final_state=None,
        exception_detail=None,
        backend_error=reason,
    )


def _normalize_diff_for_json(diff: dict[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for key, value in diff.items():
        if key in REGISTER_BITS and isinstance(value, dict):
            if key == "flag":
                normalized[key] = value
                continue

            normalized[key] = {
                inner_key: (
                    to_hex(inner_value, key)
                    if isinstance(inner_value, int)
                    else inner_value
                )
                for inner_key, inner_value in sorted(value.items())
            }
            continue
        normalized[key] = value
    return normalized
