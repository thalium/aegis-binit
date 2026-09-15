"""
Fast read/write for CPU test cases with JSONB state columns.

Assumes schema:

    CREATE TABLE instructions (
        id   serial PRIMARY KEY,
        name text UNIQUE NOT NULL,
        url  text
    );

    CREATE TABLE test_cases (
        id             bigserial PRIMARY KEY,
        instruction    text UNIQUE NOT NULL,
        opcode         text NOT NULL,
        instruction_id int NOT NULL REFERENCES instructions(id),
        initial_states jsonb  -- array of state dicts
    );

    CREATE TABLE test_results (
        id             bigserial PRIMARY KEY,
        test_case_id   bigint NOT NULL REFERENCES test_cases(id),
        state_index    int NOT NULL,
        exception_kind text,
        final_state    jsonb,
        UNIQUE (test_case_id, state_index)
    );
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any, Iterator, Optional, Sequence

import psycopg
from psycopg.rows import dict_row


def schema_sql() -> str:
    return files(__package__).joinpath("schema.sql").read_text(encoding="utf-8")


def open_db(dsn: str | None = None) -> psycopg.Connection:
    if dsn is None:
        dsn = os.environ.get(
            "X86DB_DSN", "postgresql://x86db:x86db@localhost:5432/x86db"
        )
    return psycopg.connect(dsn)


def create_schema(conn: psycopg.Connection) -> None:
    conn.execute(schema_sql())
    conn.commit()


def clear_db(conn: psycopg.Connection) -> None:
    conn.execute(
        "TRUNCATE test_results, test_cases, instruction_undefined_flags, instructions RESTART IDENTITY CASCADE"
    )
    conn.commit()


def insert_instruction(
    conn: psycopg.Connection,
    name: str,
    url: str | None,
    undefined_flags: list[str],
    tags: list[str] | None = None,
) -> int:
    conn.execute(
        "INSERT INTO instructions (name, url) VALUES (%s, %s) "
        "ON CONFLICT (name) DO UPDATE SET url = EXCLUDED.url",
        (name, url),
    )
    row = conn.execute(
        "SELECT id FROM instructions WHERE name = %s", (name,)
    ).fetchone()
    assert row is not None
    instruction_id: int = row[0]
    if undefined_flags:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO instruction_undefined_flags (instruction_id, flag) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                [(instruction_id, flag) for flag in undefined_flags],
            )
    if tags:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO instruction_tags (instruction_id, tag) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                [(instruction_id, tag) for tag in tags],
            )
    return instruction_id


def clear_instructions_by_tag(conn: psycopg.Connection, tag: str) -> None:
    conn.execute(
        "DELETE FROM instructions WHERE id IN "
        "(SELECT instruction_id FROM instruction_tags WHERE tag = %s)",
        (tag,),
    )
    conn.commit()


def tag_instructions_by_names(
    conn: psycopg.Connection, names: list[str], tag: str
) -> None:
    conn.execute(
        """INSERT INTO instruction_tags (instruction_id, tag)
           SELECT id, %s FROM instructions WHERE name = ANY(%s)
           ON CONFLICT DO NOTHING""",
        (tag, names),
    )
    conn.commit()


def insert_test_case(
    conn: psycopg.Connection,
    instruction: str,
    opcode: str,
    instruction_id: int,
    initial_states: list[dict[str, Any]],
) -> int:
    row = conn.execute(
        "INSERT INTO test_cases (instruction, opcode, instruction_id, initial_states) VALUES (%s, %s, %s, %s::jsonb) RETURNING id",
        (instruction, opcode, instruction_id, json.dumps(initial_states)),
    ).fetchone()
    assert row is not None
    return row[0]


def existing_test_case_instructions(conn: psycopg.Connection) -> set[str]:
    """The instruction text of every test case already in the corpus."""
    rows = conn.execute("SELECT instruction FROM test_cases").fetchall()
    return {row[0] for row in rows}


def append_test_case_states(
    conn: psycopg.Connection,
    instruction: str,
    initial_states: list[dict[str, Any]],
) -> None:
    """Adds more initial states to an existing test case.

    `test_cases.instruction` is unique, but one instruction can be generated
    from several concrete cases - an x87 form emits one per TOP rotation and
    tag class - and they all describe the same instruction.
    """
    conn.execute(
        "UPDATE test_cases SET initial_states = initial_states || %s::jsonb "
        "WHERE instruction = %s",
        (json.dumps(initial_states), instruction),
    )


# ── Data types ──────────────────────────────────────────────────────


X87_PHYSICAL_REGISTERS = 8


def _logical_x87_index(key: str) -> int | None:
    suffix = key.removeprefix("x87_st")
    if key.startswith("x87_st") and suffix.isdigit() and int(suffix) < X87_PHYSICAL_REGISTERS:
        return int(suffix)
    return None


def logical_x87_to_physical_state(state: dict[str, Any]) -> dict[str, Any]:
    """Convert a legacy logical ``x87_stN`` fixture to physical ``x87_rN``.

    Binit's stored and consumed representation is physical. This small helper
    exists only for importing hand-written logical stack fixtures: it maps the
    payloads and the legacy logical abridged tag byte through TOP, adds explicit
    ``x87_top``, and leaves already-physical state unchanged.
    """
    out = dict(state)
    logical = {
        index: value
        for key, value in state.items()
        if (index := _logical_x87_index(key)) is not None
    }
    physical_keys = [
        key
        for key in state
        if key.removeprefix("x87_r").isdigit()
        and key.startswith("x87_r")
        and int(key.removeprefix("x87_r")) < X87_PHYSICAL_REGISTERS
    ]
    if logical and physical_keys:
        raise ValueError("x87_stN logical and x87_rN physical fields cannot be mixed")

    status_top = (int(state.get("x87_status", 0)) >> 11) & 7
    top = int(state.get("x87_top", status_top))
    if not 0 <= top < X87_PHYSICAL_REGISTERS:
        raise ValueError(f"x87_top must be in 0..7, got {top}")
    if "x87_status" in state and "x87_top" in state and top != status_top:
        raise ValueError(f"x87_top ({top}) conflicts with x87_status.TOP ({status_top})")
    out["x87_top"] = top

    if not logical:
        return out

    for key in list(out):
        if _logical_x87_index(key) is not None:
            del out[key]
    for logical_index, value in logical.items():
        out[f"x87_r{(top + logical_index) & 7}"] = value

    if "x87_tag" in state:
        logical_tag = int(state["x87_tag"])
        out["x87_tag"] = sum(
            1 << ((top + logical_index) & 7)
            for logical_index in range(X87_PHYSICAL_REGISTERS)
            if logical_tag & (1 << logical_index)
        )
    return out


@dataclass
class CpuState:
    """Flat state map; ordinary fields are ints and raw f80 fields are hex strings."""

    regs: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict:
        # JSON can't handle full u64 natively in all parsers,
        # but postgres bigint + jsonb numeric is fine.
        return {k: v for k, v in self.regs.items()}

    @classmethod
    def from_json(cls, d: dict) -> CpuState:
        # x87 values and bounded scratch memory are lossless raw hexadecimal
        # strings, not JSON numbers. Keep them raw; other state fields are ints.
        if "scratch_memory" in d and ("mem0_value" in d or "mem1_value" in d):
            raise ValueError("scratch_memory cannot be mixed with mem0_value or mem1_value")
        scratch = d.get("scratch_memory")
        if scratch is not None:
            if not isinstance(scratch, str) or len(scratch) != 1024 or any(
                byte not in "0123456789abcdef" for byte in scratch
            ):
                raise ValueError("scratch_memory must be 1024 lowercase hexadecimal digits")
        return cls(regs={
            key: str(value)
            if key.startswith(("x87_r", "x87_st")) or key == "scratch_memory"
            else int(value)
            for key, value in d.items()
        })


@dataclass
class TestCase:
    id: int
    instruction: str
    opcode: str
    instruction_id: int
    initial_states: list[CpuState]


@dataclass
class TestResult:
    test_case_id: int
    state_index: int
    exception_kind: Optional[str]
    final_state: Optional[CpuState]


@dataclass
class ExpectationRow:
    test_case_id: int
    instruction_id: int
    instruction: str
    opcode: str
    state_index: int
    initial_state: dict[str, Any]
    expected_final_state: Optional[dict[str, Any]]
    expected_exception_kind: Optional[str]
    undefined_flags: list[str]
    instruction_tags: list[str]
    total_states: int = 0
    selected_states: int = 0
    selected_state_index: int = 0


# ── Reading (server-side cursor, constant memory) ───────────────────


def iter_test_cases(
    conninfo: str,
    *,
    batch_size: int = 5000,
    where: str = "TRUE",
) -> Iterator[TestCase]:
    """
    Stream test cases using a server-side cursor.
    Memory usage is O(batch_size), not O(total rows).

    `where` is a trusted internal SQL fragment. Pass values separately in helpers
    that accept a `params` argument.
    """
    sql = f"""
        SELECT id, instruction, opcode, instruction_id, initial_states
        FROM test_cases
        WHERE {where}
        ORDER BY id
    """
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        with conn.cursor(name="tc_cursor") as cur:
            cur.itersize = batch_size
            cur.execute(sql)
            for row in cur:
                states = [CpuState.from_json(s) for s in (row["initial_states"] or [])]
                yield TestCase(
                    id=row["id"],
                    instruction=row["instruction"],
                    opcode=row["opcode"],
                    instruction_id=row["instruction_id"],
                    initial_states=states,
                )


def iter_results(
    conninfo: str,
    *,
    batch_size: int = 5000,
    where: str = "TRUE",
) -> Iterator[TestResult]:
    """Stream test results via server-side cursor.

    `where` is a trusted internal SQL fragment.
    """
    sql = f"""
        SELECT test_case_id, state_index, exception_kind, final_state
        FROM test_results
        WHERE {where}
        ORDER BY test_case_id, state_index
    """
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        with conn.cursor(name="tr_cursor") as cur:
            cur.itersize = batch_size
            cur.execute(sql)
            for row in cur:
                fs = row["final_state"]
                yield TestResult(
                    test_case_id=row["test_case_id"],
                    state_index=row["state_index"],
                    exception_kind=row["exception_kind"],
                    final_state=CpuState.from_json(fs) if fs else None,
                )


def iter_paired(
    conninfo: str,
    *,
    batch_size: int = 5000,
) -> Iterator[tuple[TestCase, list[TestResult]]]:
    """
    Yield (test_case, [results]) pairs.
    Uses a single query with a LEFT JOIN so you get cases even
    if they have no results yet.
    """
    sql = """
        SELECT
            tc.id, tc.instruction, tc.opcode, tc.instruction_id,
            tc.initial_states,
            tr.state_index, tr.exception_kind, tr.final_state
        FROM test_cases tc
        LEFT JOIN test_results tr ON tr.test_case_id = tc.id
        ORDER BY tc.id, tr.state_index
    """
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        with conn.cursor(name="pair_cursor") as cur:
            cur.itersize = batch_size
            cur.execute(sql)

            current_tc: Optional[TestCase] = None
            current_results: list[TestResult] = []

            for row in cur:
                tc_id = row["id"]

                if current_tc is not None and current_tc.id != tc_id:
                    yield current_tc, current_results
                    current_tc = None
                    current_results = []

                if current_tc is None:
                    states = [
                        CpuState.from_json(s) for s in (row["initial_states"] or [])
                    ]
                    current_tc = TestCase(
                        id=tc_id,
                        instruction=row["instruction"],
                        opcode=row["opcode"],
                        instruction_id=row["instruction_id"],
                        initial_states=states,
                    )

                if row["state_index"] is not None:
                    fs = row["final_state"]
                    current_results.append(
                        TestResult(
                            test_case_id=tc_id,
                            state_index=row["state_index"],
                            exception_kind=row["exception_kind"],
                            final_state=CpuState.from_json(fs) if fs else None,
                        )
                    )

            if current_tc is not None:
                yield current_tc, current_results


def iter_expectation_rows(
    conninfo: str,
    *,
    batch_size: int = 2000,
    where: str = "TRUE",
    params: Sequence[object] | None = None,
    sample_states_per_case: int | None = None,
    sample_seed: int = 0,
) -> Iterator[ExpectationRow]:
    """
    Stream one fully joined expectation row per state.

    Each row includes the initial state extracted from `test_cases.initial_states`,
    the expected terminal result from `test_results`, and instruction metadata that
    the comparator needs for dataset selection and flag masking.

    `where` is a trusted internal SQL fragment; bind its values through `params`.
    """
    query_params = list(params or [])
    if sample_states_per_case is None:
        sampled_states_sql = """
        SELECT
            (elem.ordinality - 1)::int AS state_index,
            elem.value AS initial_state
        FROM jsonb_array_elements(tc.initial_states) WITH ORDINALITY AS elem(value, ordinality)
        """
    else:
        sampled_states_sql = """
        SELECT
            sampled_idx.state_index,
            tc.initial_states -> sampled_idx.state_index AS initial_state
        FROM (
            SELECT gs.state_index
            FROM generate_series(0, jsonb_array_length(tc.initial_states) - 1) AS gs(state_index)
            ORDER BY md5(tc.id::text || ':' || gs.state_index::text || ':' || %s::text), gs.state_index
            LIMIT %s
        ) AS sampled_idx
        """
        query_params = [str(sample_seed), sample_states_per_case, *query_params]

    sql = f"""
        WITH undefined_flags AS (
            SELECT instruction_id, array_agg(flag ORDER BY flag) AS undefined_flags
            FROM instruction_undefined_flags
            GROUP BY instruction_id
        ),
        instruction_tag_arrays AS (
            SELECT instruction_id, array_agg(tag ORDER BY tag) AS instruction_tags
            FROM instruction_tags
            GROUP BY instruction_id
        )
        SELECT
            tc.id AS test_case_id,
            tc.instruction_id,
            tc.instruction,
            tc.opcode,
            jsonb_array_length(tc.initial_states) AS total_states,
            COUNT(*) OVER (PARTITION BY tc.id) AS selected_states,
            (ROW_NUMBER() OVER (PARTITION BY tc.id ORDER BY sampled_states.state_index) - 1)::int AS selected_state_index,
            sampled_states.state_index,
            sampled_states.initial_state,
            tr.final_state AS expected_final_state,
            tr.exception_kind AS expected_exception_kind,
            COALESCE(uf.undefined_flags, ARRAY[]::text[]) AS undefined_flags,
            COALESCE(it.instruction_tags, ARRAY[]::text[]) AS instruction_tags
        FROM test_cases tc
        JOIN LATERAL (
            {sampled_states_sql}
        ) AS sampled_states ON TRUE
        LEFT JOIN test_results tr
            ON tr.test_case_id = tc.id
           AND tr.state_index = sampled_states.state_index
        LEFT JOIN undefined_flags uf
            ON uf.instruction_id = tc.instruction_id
        LEFT JOIN instruction_tag_arrays it
            ON it.instruction_id = tc.instruction_id
        WHERE {where}
        ORDER BY {_expectation_row_order_by_clause()}
    """
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        with conn.cursor(name="expectation_cursor") as cur:
            cur.itersize = batch_size
            cur.execute(sql, query_params)
            for row in cur:
                yield ExpectationRow(
                    test_case_id=row["test_case_id"],
                    instruction_id=row["instruction_id"],
                    instruction=row["instruction"],
                    opcode=row["opcode"],
                    total_states=row["total_states"],
                    selected_states=row["selected_states"],
                    selected_state_index=row["selected_state_index"],
                    state_index=row["state_index"],
                    initial_state=CpuState.from_json(row["initial_state"] or {}).regs,
                    expected_final_state=(
                        CpuState.from_json(row["expected_final_state"]).regs
                        if row["expected_final_state"] is not None
                        else None
                    ),
                    expected_exception_kind=row["expected_exception_kind"],
                    undefined_flags=list(row["undefined_flags"] or []),
                    instruction_tags=list(row["instruction_tags"] or []),
                )


def _expectation_row_order_by_clause() -> str:
    return """
            tc.instruction_id,
            CASE
                WHEN POSITION('[' IN tc.instruction) = 0
                 AND NOT (sampled_states.initial_state ? 'mem0_value')
                THEN 0
                ELSE 1
            END,
            tc.id,
            state_index
        """


def count_expectation_rows(
    conninfo: str,
    *,
    where: str = "TRUE",
    params: Sequence[object] | None = None,
    sample_states_per_case: int | None = None,
) -> int:
    """Count streamed expectation rows.

    `where` is a trusted internal SQL fragment; bind its values through `params`.
    """
    if sample_states_per_case is None:
        sql = f"""
            SELECT COUNT(*)
            FROM test_cases tc
            JOIN LATERAL jsonb_array_elements(tc.initial_states) AS state_elem(value)
                ON TRUE
            WHERE {where}
        """
    else:
        sql = f"""
            SELECT COALESCE(SUM(LEAST(jsonb_array_length(tc.initial_states), %s)), 0)
            FROM test_cases tc
            WHERE {where}
        """
    with psycopg.connect(conninfo) as conn:
        query_params = list(params or [])
        if sample_states_per_case is not None:
            query_params = [sample_states_per_case, *query_params]
        row = conn.execute(sql, query_params).fetchone()
    assert row is not None
    return int(row[0])


# ── Writing (bulk via COPY and execute_values) ──────────────────────


def bulk_upsert_test_cases(
    conn: psycopg.Connection,
    cases: list[TestCase],
) -> None:
    """
    Bulk upsert test cases using unnest for speed.
    Assumes instruction_id already exists.

    Explicit IDs bypass the sequence, so synchronize it after the upsert.
    """
    if not cases:
        return

    ids = [c.id for c in cases]
    instructions = [c.instruction for c in cases]
    opcodes = [c.opcode for c in cases]
    instr_ids = [c.instruction_id for c in cases]
    init_states = [json.dumps([s.to_json() for s in c.initial_states]) for c in cases]

    sql = """
        INSERT INTO test_cases (id, instruction, opcode, instruction_id, initial_states)
        SELECT * FROM unnest(
            %s::bigint[],
            %s::text[],
            %s::text[],
            %s::int[],
            %s::text[],
            %s::jsonb[]
        )
        ON CONFLICT (id) DO UPDATE SET
            instruction    = EXCLUDED.instruction,
            opcode         = EXCLUDED.opcode,
            instruction_id = EXCLUDED.instruction_id,
            initial_states = EXCLUDED.initial_states
    """
    conn.execute(sql, [ids, instructions, opcodes, instr_ids, init_states])
    conn.execute("""
        SELECT setval(
            pg_get_serial_sequence('test_cases', 'id'),
            COALESCE(MAX(id), 1),
            MAX(id) IS NOT NULL
        )
        FROM test_cases
        """)


def bulk_upsert_results(
    conn: psycopg.Connection,
    results: list[TestResult],
) -> None:
    """Bulk upsert test results."""
    if not results:
        return

    tc_ids = [r.test_case_id for r in results]
    state_idxs = [r.state_index for r in results]
    exceptions = [r.exception_kind for r in results]
    finals = [
        json.dumps(r.final_state.to_json()) if r.final_state else None for r in results
    ]

    sql = """
        INSERT INTO test_results (test_case_id, state_index, exception_kind, final_state)
        SELECT * FROM unnest(
            %s::bigint[],
            %s::int[],
            %s::text[],
            %s::jsonb[]
        )
        ON CONFLICT (test_case_id, state_index) DO UPDATE SET
            exception_kind = EXCLUDED.exception_kind,
            final_state    = EXCLUDED.final_state
    """
    conn.execute(sql, [tc_ids, state_idxs, exceptions, finals])


# ── Web / query helpers ────────────────────────────────────────────


def list_mnemonics(
    conn: psycopg.Connection,
    search: str = "",
    tag: str = "",
) -> list[dict]:
    conditions: list[str] = []
    params: list = []
    if search:
        conditions.append(
            "(i.name ILIKE %s OR EXISTS ("
            "SELECT 1 FROM test_cases tc2 WHERE tc2.instruction_id = i.id AND tc2.instruction ILIKE %s"
            "))"
        )
        params += [f"%{search}%", f"%{search}%"]
    if tag:
        conditions.append(
            "EXISTS (SELECT 1 FROM instruction_tags it WHERE it.instruction_id = i.id AND it.tag = %s)"
        )
        params.append(tag)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            SELECT i.id, i.name, i.url,
                   COUNT(tc.id) AS test_case_count,
                   COALESCE(SUM(jsonb_array_length(tc.initial_states)), 0) AS state_count,
                   EXISTS (
                       SELECT 1 FROM instruction_tags it
                       WHERE it.instruction_id = i.id AND it.tag = 'avx'
                   ) AS is_avx
            FROM instructions i
            LEFT JOIN test_cases tc ON tc.instruction_id = i.id
            {where}
            GROUP BY i.id, i.name, i.url
            HAVING COUNT(tc.id) > 0
            ORDER BY i.name
            """,
            params,
        )
        return cur.fetchall()


def count_mnemonics(
    conn: psycopg.Connection,
    search: str = "",
    tag: str = "",
) -> int:
    conditions: list[str] = []
    params: list = []
    if search:
        conditions.append(
            "(i.name ILIKE %s OR EXISTS ("
            "SELECT 1 FROM test_cases tc WHERE tc.instruction_id = i.id AND tc.instruction ILIKE %s"
            "))"
        )
        params += [f"%{search}%", f"%{search}%"]
    if tag:
        conditions.append(
            "EXISTS (SELECT 1 FROM instruction_tags it WHERE it.instruction_id = i.id AND it.tag = %s)"
        )
        params.append(tag)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    row = conn.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT i.id FROM instructions i
            LEFT JOIN test_cases tc ON tc.instruction_id = i.id
            {where}
            GROUP BY i.id
            HAVING COUNT(tc.id) > 0
        ) sub
        """,
        params,
    ).fetchone()
    return row[0]


def get_mnemonic(conn: psycopg.Connection, instruction_id: int) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT i.id, i.name, i.url,
                   COUNT(tc.id) AS test_case_count,
                   EXISTS (
                       SELECT 1 FROM instruction_tags it
                       WHERE it.instruction_id = i.id AND it.tag = 'avx'
                   ) AS is_avx
            FROM instructions i
            LEFT JOIN test_cases tc ON tc.instruction_id = i.id
            WHERE i.id = %s
            GROUP BY i.id, i.name, i.url
            """,
            (instruction_id,),
        )
        return cur.fetchone()


def list_test_cases_for_mnemonic(
    conn: psycopg.Connection,
    instruction_id: int,
    limit: int = 200,
    offset: int = 0,
) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT tc.id, tc.instruction, tc.opcode,
                   jsonb_array_length(tc.initial_states) AS state_count
            FROM test_cases tc
            WHERE tc.instruction_id = %s
            ORDER BY tc.instruction
            LIMIT %s OFFSET %s
            """,
            (instruction_id, limit, offset),
        )
        return cur.fetchall()


def count_test_cases_for_mnemonic(conn: psycopg.Connection, instruction_id: int) -> int:
    row = conn.execute(
        "SELECT COUNT(*) FROM test_cases WHERE instruction_id = %s", (instruction_id,)
    ).fetchone()
    return row[0]


def search_for_autocomplete(conn: psycopg.Connection, q: str, limit: int = 10) -> dict:
    if not q:
        return {"mnemonics": [], "test_cases": []}
    pattern = f"%{q}%"
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT id, name FROM instructions WHERE name ILIKE %s ORDER BY name LIMIT %s",
            (pattern, limit),
        )
        mnemonics = [dict(r) for r in cur.fetchall()]
        cur.execute(
            """
            SELECT tc.id, tc.instruction, tc.instruction_id
            FROM test_cases tc
            WHERE tc.instruction ILIKE %s
            ORDER BY tc.instruction
            LIMIT %s
            """,
            (pattern, limit),
        )
        test_cases = [dict(r) for r in cur.fetchall()]
    return {"mnemonics": mnemonics, "test_cases": test_cases}


def count_test_cases(conn: psycopg.Connection, search: str = "", tag: str = "") -> int:
    conditions = []
    params: list = []
    if search:
        conditions.append("(tc.instruction ILIKE %s OR tc.opcode ILIKE %s)")
        params += [f"%{search}%", f"%{search}%"]
    if tag:
        conditions.append(
            "EXISTS (SELECT 1 FROM instruction_tags it WHERE it.instruction_id = tc.instruction_id AND it.tag = %s)"
        )
        params.append(tag)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    row = conn.execute(f"SELECT COUNT(*) FROM test_cases tc {where}", params).fetchone()
    return row[0]


def count_test_results(conn: psycopg.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM test_results").fetchone()[0]


def list_test_cases(
    conn: psycopg.Connection,
    limit: int = 50,
    offset: int = 0,
    search: str = "",
    tag: str = "",
) -> list[dict]:
    conditions = []
    params: list = []
    if search:
        conditions.append("(tc.instruction ILIKE %s OR tc.opcode ILIKE %s)")
        params += [f"%{search}%", f"%{search}%"]
    if tag:
        conditions.append(
            "EXISTS (SELECT 1 FROM instruction_tags it WHERE it.instruction_id = tc.instruction_id AND it.tag = %s)"
        )
        params.append(tag)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    params += [limit, offset]
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            SELECT tc.id, tc.instruction, tc.opcode, i.name AS instruction_name,
                   EXISTS (
                       SELECT 1 FROM instruction_tags it
                       WHERE it.instruction_id = tc.instruction_id AND it.tag = 'avx'
                   ) AS is_avx
            FROM test_cases tc JOIN instructions i ON i.id = tc.instruction_id
            {where}
            ORDER BY tc.id LIMIT %s OFFSET %s
            """,
            params,
        )
        return cur.fetchall()


def get_test_case(conn: psycopg.Connection, tc_id: int) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT tc.id, tc.instruction, tc.opcode,
                   i.name AS instruction_name, i.id AS instruction_id, i.url
            FROM test_cases tc JOIN instructions i ON i.id = tc.instruction_id
            WHERE tc.id = %s
            """,
            (tc_id,),
        )
        return cur.fetchone()


def get_undefined_flags(conn: psycopg.Connection, instruction_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT flag FROM instruction_undefined_flags WHERE instruction_id = %s ORDER BY flag",
        (instruction_id,),
    ).fetchall()
    return [row[0] for row in rows]


def count_states(conn: psycopg.Connection, tc_id: int) -> int:
    row = conn.execute(
        "SELECT jsonb_array_length(initial_states) FROM test_cases WHERE id = %s",
        (tc_id,),
    ).fetchone()
    return row[0] if row else 0


def get_states_page(
    conn: psycopg.Connection, tc_id: int, limit: int = 50, offset: int = 0
) -> tuple[list[str], list[dict]]:
    """
    Returns (reg_names, pivoted_states) where each state is:
      {"state_index": int, "regs": {name: {"initial_value", "final_value", "exception_kind"}}}
    """
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            WITH states AS (
                SELECT (elem.ordinality - 1)::int AS state_index,
                       elem.value AS initial_state
                FROM test_cases,
                     jsonb_array_elements(initial_states) WITH ORDINALITY AS elem(value, ordinality)
                WHERE test_cases.id = %s
                ORDER BY state_index
                LIMIT %s OFFSET %s
            )
            SELECT s.state_index, s.initial_state, tr.final_state, tr.exception_kind
            FROM states s
            LEFT JOIN test_results tr ON tr.test_case_id = %s AND tr.state_index = s.state_index
            ORDER BY s.state_index
            """,
            (tc_id, limit, offset, tc_id),
        )
        rows = cur.fetchall()

    if not rows:
        return [], []

    reg_names = list(
        dict.fromkeys(name for row in rows for name in row["initial_state"].keys())
    )

    pivoted = []
    for row in rows:
        initial = row["initial_state"]
        final = row["final_state"]
        exc = row["exception_kind"]
        regs = {
            name: (
                {
                    "initial_value": initial.get(name),
                    "final_value": final.get(name) if final else None,
                    "exception_kind": exc,
                }
                if name in initial
                else None
            )
            for name in reg_names
        }
        pivoted.append({"state_index": row["state_index"], "regs": regs})

    return reg_names, pivoted


def clear_test_results(conn: psycopg.Connection) -> None:
    conn.execute("TRUNCATE test_results")
    conn.commit()


# ── Batched write wrapper ──────────────────────────────────────────


def write_results_batched(
    conninfo: str,
    results: Iterator[TestResult],
    batch_size: int = 5000,
) -> int:
    """
    Consume an iterator of results, writing in batches.
    Returns total count written.
    """
    total = 0
    batch: list[TestResult] = []

    with psycopg.connect(conninfo) as conn:
        for r in results:
            batch.append(r)
            if len(batch) >= batch_size:
                bulk_upsert_results(conn, batch)
                conn.commit()
                total += len(batch)
                batch.clear()

        if batch:
            bulk_upsert_results(conn, batch)
            conn.commit()
            total += len(batch)

    return total
