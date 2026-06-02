from __future__ import annotations

import argparse
import os
from typing import Iterable, Sequence

from db import ExpectationRow, count_expectation_rows, iter_expectation_rows
from lifter_compare.comparison import (
    RunStats,
    backend_error_result,
    build_dataset_where_clause,
    compare_execution,
    mismatch_csv_row,
    open_mismatch_writer,
    validate_scalar_row,
)
from lifter_compare.backends import available_backend_names, create_backend

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

DEFAULT_DSN = os.environ.get(
    "X86DB_DSN", "postgresql://x86db:x86db@localhost:5432/x86db"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay x86db test rows in a tool backend and write one CSV row per "
            "mismatching execution."
        )
    )
    parser.add_argument(
        "--tool",
        default="angr",
        choices=available_backend_names(),
        help="backend used to re-execute test rows",
    )
    parser.add_argument(
        "--dataset",
        default="scalar",
        choices=("scalar",),
        help="dataset selector",
    )
    parser.add_argument(
        "--instruction-like",
        help="substring filter applied to instruction text and opcode",
    )
    parser.add_argument(
        "--test-case-id",
        type=int,
        action="append",
        default=[],
        help="limit execution to one or more specific test case ids",
    )
    parser.add_argument(
        "--limit-states",
        type=int,
        help="stop after processing this many state rows",
    )
    parser.add_argument(
        "--sample-states-per-case",
        type=int,
        help="test only this many deterministic pseudo-random state pairs per test case",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=0,
        help="seed used when --sample-states-per-case is enabled",
    )
    parser.add_argument(
        "--output",
        help="CSV destination for mismatches",
    )
    parser.add_argument(
        "--dsn",
        default=DEFAULT_DSN,
        help="Postgres DSN for x86db",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.sample_states_per_case is not None and args.sample_states_per_case <= 0:
        parser.error("--sample-states-per-case must be greater than 0")

    output_path = args.output or f"candidates/{args.tool}_mismatches.csv"
    where, params = build_dataset_where_clause(
        args.dataset,
        instruction_like=args.instruction_like,
        test_case_ids=args.test_case_id,
    )
    total_rows = count_expectation_rows(
        args.dsn,
        where=where,
        params=params,
        sample_states_per_case=args.sample_states_per_case,
    )
    backend = create_backend(args.tool)
    stats = RunStats()
    csv_handle, csv_writer = open_mismatch_writer(output_path)
    progress = _make_progress_bar(total_rows)

    try:
        stats = process_rows(
            rows=iter_expectation_rows(
                args.dsn,
                where=where,
                params=params,
                sample_states_per_case=args.sample_states_per_case,
                sample_seed=args.sample_seed,
            ),
            backend=backend,
            tool=args.tool,
            csv_handle=csv_handle,
            csv_writer=csv_writer,
            limit_states=args.limit_states,
            progress=progress,
        )
    finally:
        if progress is not None:
            progress.close()
        csv_handle.close()

    print(
        "processed={processed} mismatches={mismatches} expected_exceptions={exceptions} "
        "backend_errors={backend_errors} skipped_after_failure={skipped} "
        "sampled_per_case={sampled_per_case} sample_seed={sample_seed} "
        "elapsed={elapsed:.2f}s output={output}".format(
            processed=stats.rows_processed,
            mismatches=stats.mismatches_written,
            exceptions=stats.expected_exceptions_seen,
            backend_errors=stats.backend_errors,
            skipped=stats.rows_skipped_after_failure,
            sampled_per_case=args.sample_states_per_case or "all",
            sample_seed=(
                args.sample_seed if args.sample_states_per_case is not None else "n/a"
            ),
            elapsed=stats.elapsed_seconds,
            output=output_path,
        )
    )
    return 0


def main() -> int:
    return run()


def process_rows(
    *,
    rows: Iterable[ExpectationRow],
    backend,
    tool: str,
    csv_handle,
    csv_writer,
    limit_states: int | None,
    progress,
) -> RunStats:
    stats = RunStats()
    failed_instruction_ids: set[int] = set()

    for row in rows:
        if limit_states is not None and stats.rows_processed >= limit_states:
            break

        _update_progress(progress, row)

        if row.instruction_id in failed_instruction_ids:
            stats.rows_skipped_after_failure += 1
            _advance_progress(progress)
            continue

        stats.rows_processed += 1
        if row.expected_exception_kind is not None:
            stats.expected_exceptions_seen += 1

        contract_error = validate_scalar_row(row)
        if contract_error is not None:
            actual = backend_error_result(
                f"scalar contract violation: {contract_error}"
            )
        elif not backend.supports_case(row):
            actual = backend_error_result(
                f"{tool} does not support opcode {row.opcode}"
            )
        else:
            actual = backend.run_case(row)

        if actual.outcome_class == "backend_error":
            stats.backend_errors += 1

        comparison = compare_execution(row, actual)
        if comparison.matches:
            _advance_progress(progress)
            continue

        csv_writer.writerow(
            mismatch_csv_row(
                tool=tool,
                row=row,
                actual=actual,
                comparison=comparison,
            )
        )
        csv_handle.flush()
        stats.mismatches_written += 1
        failed_instruction_ids.add(row.instruction_id)
        _emit_failure(progress, row, comparison.mismatch_reason or "unknown_mismatch")
        _advance_progress(progress)

    return stats


def _make_progress_bar(total_rows: int):
    if tqdm is None:
        return None
    return tqdm(total=total_rows, unit="state", dynamic_ncols=True)


def _update_progress(progress, row: ExpectationRow) -> None:
    if progress is None:
        return
    io_left = (
        max(row.selected_states - row.selected_state_index - 1, 0)
        if row.selected_states
        else "?"
    )
    progress.set_description_str(row.instruction, refresh=False)
    progress.set_postfix_str(
        f"io_left={io_left} sampled={row.selected_states}/{row.total_states}",
        refresh=False,
    )


def _advance_progress(progress) -> None:
    if progress is not None:
        progress.update(1)


def _emit_failure(progress, row: ExpectationRow, mismatch_reason: str) -> None:
    mnemonic = row.instruction.split(maxsplit=1)[0] if row.instruction else "?"
    message = (
        f"\033[31mFAIL {row.instruction} (test_case_id={row.test_case_id}, "
        f"state_index={row.state_index}, reason={mismatch_reason}); "
        f"skipping further rows for mnemonic {mnemonic}\033[0m"
    )
    if progress is not None:
        progress.write(message)
        return
    print(message)


if __name__ == "__main__":
    raise SystemExit(main())
