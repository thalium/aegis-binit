"""The validator must fail on the corpus defects that motivated it.

Each case here reproduces a real defect from the x87/MMX migration, all of
which passed generation with a zero exit status.
"""
from __future__ import annotations

from typing import Any

from generator.insn_parser import InstructionSpec
from generator.make_test_cases import (
    X87_CONTROL_RESET,
    _build_concrete_cases,
    _build_initial_states,
    _format_instruction,
)
from generator.validate_corpus import validate


class FakeConn:
    """Stands in for the psycopg connection `validate` reads from."""

    def __init__(self, rows: list[tuple[str, list[dict[str, Any]]]]) -> None:
        self._rows = rows

    def execute(self, _query: str) -> list[tuple[str, list[dict[str, Any]]]]:
        return self._rows


def _spec(name: str, args: list[list[str]], pool: str, reads: list[str] | None = None):
    return InstructionSpec(
        name=name,
        args=args,
        url="https://example.invalid/",
        implicit_reads=reads or [],
        implicit_writes=[],
        stack_read=False,
        stack_write=False,
        value_pool=pool,
        undefined_flags=[],
        control_flow=False,
        source_key=name,
    )


def _corpus(specs: dict[str, InstructionSpec]) -> list[tuple[str, list[dict]]]:
    """Builds the corpus the generator would actually store."""
    merged: dict[str, list[dict]] = {}
    for name, spec in specs.items():
        for form in spec.args:
            for case in _build_concrete_cases(
                name,
                form,
                implicit_reads=spec.implicit_reads,
                implicit_writes=spec.implicit_writes,
                value_pool=spec.value_pool,
            ):
                text = _format_instruction(name, list(case.operands))
                merged.setdefault(text, []).extend(_build_initial_states(case))
    return list(merged.items())


def test_a_faithful_corpus_passes() -> None:
    specs = {"FSQRT": _spec("FSQRT", [[]], "x87")}
    assert validate(FakeConn(_corpus(specs)), specs) == []


def test_catches_a_pool_that_never_reached_the_states() -> None:
    # The `value_pool` argument was not threaded into the entrypoint, so this
    # instruction generated a single empty state.
    specs = {"FSQRT": _spec("FSQRT", [[]], "x87")}
    problems = validate(FakeConn([("fsqrt", [{}])]), specs)
    assert problems and "fsqrt" in problems[0]


def test_catches_variants_dropped_by_deduplication() -> None:
    # Cases sharing an operand spelling were deduplicated by instruction text,
    # so only the first TOP rotation and tag class survived.
    specs = {"FSQRT": _spec("FSQRT", [[]], "x87")}
    full = _corpus(specs)
    text, states = full[0]
    kept = [s for s in states if s["x87_tag"] == 0xFF]
    assert kept and len(kept) < len(states)
    problems = validate(FakeConn([(text, kept)]), specs)
    assert any("x87_tag" in p for p in problems)


def test_catches_a_dimension_pinned_to_one_value() -> None:
    # The control word was pinned to the reset value, so the rounding and
    # precision cross-product silently disappeared.
    specs = {"FDIV": _spec("FDIV", [["st", "sti"]], "x87", ["x87_control"])}
    text, states = _corpus(specs)[0]
    pinned = [{**s, "x87_control": X87_CONTROL_RESET} for s in states]
    problems = validate(FakeConn([(text, pinned)]), specs)
    assert any("x87_control" in p for p in problems)


def test_catches_an_instruction_missing_from_the_corpus() -> None:
    specs = {"FSQRT": _spec("FSQRT", [[]], "x87")}
    problems = validate(FakeConn([]), specs)
    assert problems and "absent from the corpus" in problems[0]
