import json
import os
from pathlib import Path
from typing import Any

import duckdb

DEFAULT_EXPORT_DIR = Path(__file__).with_name("export") / "latest"


def get_export_dir() -> Path:
    return Path(os.environ.get("PARQUET_EXPORT_DIR", DEFAULT_EXPORT_DIR)).resolve()


def list_export_files() -> list[str]:
    export_dir = get_export_dir()

    files = [
        "instructions.parquet",
        "test_cases.parquet",
        "test_results.parquet",
    ]

    return [name for name in files if (export_dir / name).is_file()]


def _parquet_path(filename: str) -> str:
    path = get_export_dir() / filename
    if not path.is_file():
        raise FileNotFoundError(f"missing export file: {path}")
    return str(path)


def open_db() -> duckdb.DuckDBPyConnection:
    """
    Opens an in-memory DuckDB connection and loads the Parquet export into
    DuckDB tables.

    The export is small enough to fit comfortably in RAM, so this avoids
    repeated Parquet scans on each request.
    """
    con = duckdb.connect(database=":memory:", read_only=False)

    instructions = _parquet_path("instructions.parquet")
    test_cases = _parquet_path("test_cases.parquet")
    test_results = _parquet_path("test_results.parquet")

    con.execute("PRAGMA threads=4")

    con.read_parquet(instructions).create_view("instructions_raw")
    con.read_parquet(test_cases).create_view("test_cases_raw")
    con.read_parquet(test_results).create_view("test_results_raw")

    con.execute("""
        CREATE TABLE instructions AS
        SELECT * FROM instructions_raw
    """)

    con.execute("""
        CREATE TABLE test_cases AS
        SELECT * FROM test_cases_raw
    """)

    con.execute("""
        CREATE TABLE test_results AS
        SELECT * FROM test_results_raw
    """)

    con.execute("""
        CREATE TABLE instruction_stats AS
        SELECT
            tc.instruction_id,
            count(*)::BIGINT AS test_case_count,
            count(tr.test_case_id)::BIGINT AS state_count
        FROM test_cases tc
        LEFT JOIN test_results tr
            ON tr.test_case_id = tc.test_case_id
        GROUP BY tc.instruction_id
    """)

    con.execute("""
        CREATE TABLE db_stats AS
        SELECT
            (SELECT count(*)::BIGINT FROM instructions) AS mnemonic_count,
            (SELECT count(*)::BIGINT FROM test_cases) AS test_case_count,
            (SELECT count(*)::BIGINT FROM test_results) AS state_count
    """)

    con.execute("""
        CREATE INDEX idx_instructions_instruction_id
        ON instructions(instruction_id)
    """)

    con.execute("""
        CREATE INDEX idx_test_cases_instruction_id
        ON test_cases(instruction_id)
    """)

    con.execute("""
        CREATE INDEX idx_test_cases_test_case_id
        ON test_cases(test_case_id)
    """)

    con.execute("""
        CREATE INDEX idx_test_results_test_case_id
        ON test_results(test_case_id)
    """)

    con.execute("""
        CREATE INDEX idx_test_results_case_state
        ON test_results(test_case_id, state_index)
    """)

    return con


def _rows(cur) -> list[dict[str, Any]]:
    cols = [desc[0] for desc in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _one(cur) -> dict[str, Any] | None:
    rows = _rows(cur)
    return rows[0] if rows else None


def count_test_results(con) -> int:
    return con.execute("""
        SELECT state_count
        FROM db_stats
    """).fetchone()[0]


def list_mnemonics(
    con, *, search: str = "", tag: str = "", limit: int | None = None
) -> list[dict[str, Any]]:
    where = []
    params: list[Any] = []

    if search:
        where.append(
            "(i.name ILIKE ? OR EXISTS ("
            "SELECT 1 FROM test_cases tc "
            "WHERE tc.instruction_id = i.instruction_id "
            "AND tc.instruction ILIKE ?"
            "))"
        )
        params.extend([f"%{search}%", f"%{search}%"])

    if tag:
        where.append("list_contains(i.tags, ?)")
        params.append(tag)

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""

    limit_sql = ""
    if limit is not None:
        limit_sql = "LIMIT ?"
        params.append(limit)

    cur = con.execute(
        f"""
        SELECT
            i.instruction_id AS id,
            i.instruction_id,
            i.name,
            i.url,
            i.tags,
            i.undefined_flags,
            coalesce(s.test_case_count, 0)::BIGINT AS test_case_count,
            coalesce(s.state_count, 0)::BIGINT AS state_count
        FROM instructions i
        LEFT JOIN instruction_stats s
            ON s.instruction_id = i.instruction_id
        {where_sql}
        ORDER BY i.name
        {limit_sql}
        """,
        params,
    )

    return _rows(cur)


def count_mnemonics(con, *, search: str = "", tag: str = "") -> int:
    where = []
    params: list[Any] = []

    if search:
        where.append(
            "(i.name ILIKE ? OR EXISTS ("
            "SELECT 1 FROM test_cases tc "
            "WHERE tc.instruction_id = i.instruction_id "
            "AND tc.instruction ILIKE ?"
            "))"
        )
        params.extend([f"%{search}%", f"%{search}%"])

    if tag:
        where.append("list_contains(i.tags, ?)")
        params.append(tag)

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""

    return con.execute(
        f"""
        SELECT count(*)::BIGINT
        FROM instructions i
        {where_sql}
        """,
        params,
    ).fetchone()[0]


def get_mnemonic(con, instruction_id: int) -> dict[str, Any] | None:
    cur = con.execute(
        """
        SELECT
            instruction_id AS id,
            instruction_id,
            name,
            url,
            tags,
            undefined_flags,
            list_contains(tags, 'avx') AS is_avx
        FROM instructions
        WHERE instruction_id = ?
        """,
        [instruction_id],
    )

    return _one(cur)


def list_test_cases_for_mnemonic(
    con,
    instruction_id: int,
    *,
    limit: int,
    offset: int,
) -> list[dict[str, Any]]:
    cur = con.execute(
        """
        SELECT
            test_case_id AS id,
            test_case_id,
            instruction,
            opcode,
            instruction_id,
            instruction_name,
            initial_state_count,
            initial_state_count AS state_count
        FROM test_cases
        WHERE instruction_id = ?
        ORDER BY test_case_id
        LIMIT ?
        OFFSET ?
        """,
        [instruction_id, limit, offset],
    )

    return _rows(cur)


def count_test_cases_for_mnemonic(con, instruction_id: int) -> int:
    return con.execute(
        """
        SELECT count(*)::BIGINT
        FROM test_cases
        WHERE instruction_id = ?
        """,
        [instruction_id],
    ).fetchone()[0]


def search_for_autocomplete(con, q: str, *, limit: int) -> dict[str, list[dict[str, Any]]]:
    if not q:
        return {"mnemonics": [], "test_cases": []}

    mnemonics = _rows(con.execute(
        """
        SELECT
            instruction_id AS id,
            instruction_id,
            name
        FROM instructions
        WHERE name ILIKE ?
        ORDER BY
            CASE
                WHEN name ILIKE ? THEN 0
                ELSE 1
            END,
            name
        LIMIT ?
        """,
        [f"%{q}%", f"{q}%", limit],
    ))

    test_cases = _rows(con.execute(
        """
        SELECT
            test_case_id AS id,
            test_case_id,
            instruction
        FROM test_cases
        WHERE instruction ILIKE ?
        ORDER BY
            CASE
                WHEN instruction ILIKE ? THEN 0
                ELSE 1
            END,
            instruction
        LIMIT ?
        """,
        [f"%{q}%", f"{q}%", limit],
    ))

    return {
        "mnemonics": mnemonics,
        "test_cases": test_cases,
    }


def get_test_case(con, tc_id: int) -> dict[str, Any] | None:
    cur = con.execute(
        """
        SELECT
            test_case_id AS id,
            test_case_id,
            instruction,
            opcode,
            instruction_id,
            instruction_name,
            initial_states,
            initial_state_count
        FROM test_cases
        WHERE test_case_id = ?
        """,
        [tc_id],
    )

    row = _one(cur)
    if row is None:
        return None

    # Keep both raw JSON text and decoded JSON available for templates.
    row["initial_states_json"] = _decode_json(row.get("initial_states"), default=[])

    return row


def get_undefined_flags(con, instruction_id: int) -> list[str]:
    row = con.execute(
        """
        SELECT undefined_flags
        FROM instructions
        WHERE instruction_id = ?
        """,
        [instruction_id],
    ).fetchone()

    if row is None or row[0] is None:
        return []

    return list(row[0])


def count_states(con, tc_id: int) -> int:
    return con.execute(
        """
        SELECT count(*)::BIGINT
        FROM test_results
        WHERE test_case_id = ?
        """,
        [tc_id],
    ).fetchone()[0]


def get_states_page(
    con,
    tc_id: int,
    *,
    limit: int,
    offset: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Returns state rows for the test-case page.

    This function tries to preserve the likely shape expected by your template:
      - reg_names: sorted register names discovered in initial/final states
      - pivoted: one row per state_index

    It assumes initial_states and final_state are JSON objects or arrays of objects.
    """
    tc = get_test_case(con, tc_id)
    if tc is None:
        return [], []

    initial_states = tc.get("initial_states_json") or []

    cur = con.execute(
        """
        SELECT
            state_index,
            exception_kind,
            final_state
        FROM test_results
        WHERE test_case_id = ?
        ORDER BY state_index
        LIMIT ?
        OFFSET ?
        """,
        [tc_id, limit, offset],
    )

    rows = _rows(cur)

    reg_names: set[str] = set()
    pivoted: list[dict[str, Any]] = []

    for result in rows:
        state_index = result["state_index"]

        initial_state = None
        if isinstance(initial_states, list) and 0 <= state_index < len(initial_states):
            initial_state = initial_states[state_index]

        final_state = _decode_json(result.get("final_state"), default=None)

        initial_regs = _extract_registers(initial_state)
        final_regs = _extract_registers(final_state)

        reg_names.update(initial_regs.keys())
        reg_names.update(final_regs.keys())

        exc = result.get("exception_kind")

        regs = {}
        for name in sorted(set(initial_regs) | set(final_regs)):
            regs[name] = {
                "initial_value": initial_regs.get(name),
                "final_value": final_regs.get(name),
                "exception_kind": exc,
                "changed": initial_regs.get(name) != final_regs.get(name),
            }

        pivoted.append(
            {
                "state_index": state_index,
                "exception_kind": exc,
                "initial_state": initial_state,
                "final_state": final_state,
                "initial_regs": initial_regs,
                "final_regs": final_regs,
                "regs": regs,
            }
        )

    return sorted(reg_names), pivoted


def _decode_json(value: Any, *, default: Any) -> Any:
    if value is None:
        return default

    if isinstance(value, (dict, list)):
        return value

    if not isinstance(value, str):
        return default

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def _extract_registers(state: Any) -> dict[str, Any]:
    """
    Best-effort register extraction.

    Handles common shapes:

      {"rax": 1, "rbx": 2}

      {"registers": {"rax": 1, "rbx": 2}}

      {"regs": {"rax": 1, "rbx": 2}}

    If your JSON state has a different structure, adjust this function.
    """
    if not isinstance(state, dict):
        return {}

    for key in ("registers", "regs"):
        value = state.get(key)
        if isinstance(value, dict):
            return value

    # Fallback: treat scalar top-level fields as displayable state fields.
    return {
        key: value
        for key, value in state.items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }
