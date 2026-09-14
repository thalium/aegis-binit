#!/usr/bin/env python3
"""Cross-checks the generated corpus against the model that produced it.

Generation can succeed and still emit a corpus that tests nothing: a state
field the metadata declares can end up pinned to one value, so a whole
dimension silently disappears. Exit status alone does not catch that, because
nothing failed - the states were simply less interesting than intended.

This compares, per test case and per field, the distinct values the generator
model says should appear against the ones actually stored, and reports any
field that collapsed.
"""
from __future__ import annotations

import argparse
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterable

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generator.insn_parser import InstructionSpec, parse_instruction_json
from generator.make_test_cases import (
    ConcreteInstructionCase,
    _build_concrete_cases,
    _encode_state_value,
    _format_instruction,
    _has_unsupported_implicit_memory_access,
)

SOURCE_FILE = Path(__file__).resolve().parent / "data" / "insn.json"


class ValidationError(Exception):
    pass


def _expected_field_values(
    cases: Iterable[ConcreteInstructionCase],
) -> dict[str, set[Any]]:
    """The values each field should take across every case sharing a spelling.

    Derived from the `StateField` definitions rather than by materialising the
    Cartesian product, so this stays cheap for a multi-million-state corpus.
    """
    expected: dict[str, set[Any]] = defaultdict(set)
    for case in cases:
        for name, value in case.fixed_state.items():
            expected[name].add(_encode_state_value(name, value))
        for field in case.varying_fields:
            for value in field.values:
                expected[field.name].add(_encode_state_value(field.name, value))
    return expected


def _concrete_cases_by_instruction(
    specs: dict[str, InstructionSpec],
) -> dict[str, list[ConcreteInstructionCase]]:
    by_instruction: dict[str, list[ConcreteInstructionCase]] = defaultdict(list)
    for _, spec in sorted(specs.items()):
        if _has_unsupported_implicit_memory_access(
            spec.name, spec.implicit_reads, spec.implicit_writes
        ):
            continue
        for form in spec.args:
            for case in _build_concrete_cases(
                spec.name,
                form,
                implicit_reads=spec.implicit_reads,
                implicit_writes=spec.implicit_writes,
                stack_read=spec.stack_read,
                stack_write=spec.stack_write,
                control_flow=spec.control_flow,
                value_pool=spec.value_pool,
                mxcsr=spec.mxcsr,
                avx=spec.avx,
            ):
                text = _format_instruction(spec.name, list(case.operands))
                by_instruction[text].append(case)
    return by_instruction


def _stored_field_values(conn: Any) -> dict[str, dict[str, set[Any]]]:
    stored: dict[str, dict[str, set[Any]]] = {}
    rows = conn.execute("SELECT instruction, initial_states FROM test_cases")
    for instruction, states in rows:
        seen: dict[str, set[Any]] = defaultdict(set)
        for state in states:
            for name, value in state.items():
                seen[name].add(value)
        stored[instruction] = seen
    return stored


def validate(conn: Any, specs: dict[str, InstructionSpec]) -> list[str]:
    """Returns one message per field that lost values it should have had."""
    problems: list[str] = []
    expected_by_instruction = _concrete_cases_by_instruction(specs)
    stored = _stored_field_values(conn)

    for instruction, cases in sorted(expected_by_instruction.items()):
        seen = stored.get(instruction)
        if seen is None:
            problems.append(f"{instruction}: absent from the corpus")
            continue
        expected = _expected_field_values(cases)
        for name, values in sorted(expected.items()):
            actual = seen.get(name)
            if actual is None:
                problems.append(f"{instruction}: state field {name!r} was never stored")
                continue
            missing = values - actual
            if missing:
                problems.append(
                    f"{instruction}: state field {name!r} collapsed to "
                    f"{len(actual)} of {len(values)} expected values"
                )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", default=None)
    args = parser.parse_args()

    from db import open_db

    specs = parse_instruction_json(SOURCE_FILE, expand_templates=True).instructions
    with open_db(args.dsn) as conn:
        problems = validate(conn, specs)

    if problems:
        print(f"corpus validation FAILED: {len(problems)} problems")
        for problem in problems[:40]:
            print(f"  {problem}")
        if len(problems) > 40:
            print(f"  ... and {len(problems) - 40} more")
        return 1
    print(f"corpus validation OK: {len(specs)} instructions, every declared field varies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
