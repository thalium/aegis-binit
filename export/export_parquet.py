#!/usr/bin/env python3

import argparse
import json
import os
import shutil
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import psycopg
from psycopg.rows import dict_row

DEFAULT_DSN = os.environ.get(
    "X86DB_DSN", "postgresql://x86db:x86db@localhost:5432/x86db"
)

EXPORT_QUERIES = {
    "instructions": """
        SELECT
            i.id AS instruction_id,
            i.name,
            i.url,
            COALESCE(
                array_agg(DISTINCT it.tag) FILTER (WHERE it.tag IS NOT NULL),
                ARRAY[]::text[]
            ) AS tags,
            COALESCE(
                array_agg(DISTINCT uf.flag) FILTER (WHERE uf.flag IS NOT NULL),
                ARRAY[]::text[]
            ) AS undefined_flags
        FROM instructions i
        LEFT JOIN instruction_tags it
            ON it.instruction_id = i.id
        LEFT JOIN instruction_undefined_flags uf
            ON uf.instruction_id = i.id
        GROUP BY i.id, i.name, i.url
        ORDER BY i.id;
    """,

    "test_cases": """
        SELECT
            tc.id AS test_case_id,
            tc.instruction,
            tc.opcode,
            tc.instruction_id,
            i.name AS instruction_name,
            tc.initial_states::text AS initial_states,
            jsonb_array_length(tc.initial_states) AS initial_state_count
        FROM test_cases tc
        JOIN instructions i
            ON i.id = tc.instruction_id
        ORDER BY tc.id;
    """,

    "test_results": """
        SELECT
            tr.test_case_id,
            tr.state_index,
            tc.instruction_id,
            i.name AS instruction_name,
            tc.opcode,
            tr.exception_kind,
            tr.final_state::text AS final_state
        FROM test_results tr
        JOIN test_cases tc
            ON tc.id = tr.test_case_id
        JOIN instructions i
            ON i.id = tc.instruction_id
        ORDER BY tr.test_case_id, tr.state_index;
    """,
}


SCHEMAS = {
    "instructions": pa.schema([
        ("instruction_id", pa.int32()),
        ("name", pa.string()),
        ("url", pa.string()),
        ("tags", pa.list_(pa.string())),
        ("undefined_flags", pa.list_(pa.string())),
    ]),

    "test_cases": pa.schema([
        ("test_case_id", pa.int64()),
        ("instruction", pa.string()),
        ("opcode", pa.string()),
        ("instruction_id", pa.int32()),
        ("instruction_name", pa.string()),
        ("initial_states", pa.string()),
        ("initial_state_count", pa.int32()),
    ]),

    "test_results": pa.schema([
        ("test_case_id", pa.int64()),
        ("state_index", pa.int32()),
        ("instruction_id", pa.int32()),
        ("instruction_name", pa.string()),
        ("opcode", pa.string()),
        ("exception_kind", pa.string()),
        ("final_state", pa.string()),
    ]),
}


# test_case_id -> per-state-index sets of the keys that state may keep.
AllowedKeys = dict[int, list[frozenset[str]]]


def build_allowed_keys(conn: psycopg.Connection) -> AllowedKeys:
    """
    Read the initial-state key sets once, from test_cases.

    Joining initial_states into the results query instead would ship the whole
    blob — tens of kilobytes — once per result state, and reparse it every
    time. Key sets repeat heavily across states, so they are interned.
    """
    lookup: AllowedKeys = {}
    interned: dict[tuple[str, ...], frozenset[str]] = {}

    with conn.cursor(name="export_allowed_keys") as cur:
        cur.itersize = 500
        cur.execute("SELECT id, initial_states::text FROM test_cases ORDER BY id;")
        for test_case_id, initial_states in cur:
            states = _decode_json(initial_states)
            if not isinstance(states, list):
                continue
            per_state = []
            for state in states:
                if not isinstance(state, dict):
                    per_state.append(frozenset())
                    continue
                key = tuple(sorted(state))
                keys = interned.get(key)
                if keys is None:
                    keys = frozenset(key) | {"flag"}
                    interned[key] = keys
                per_state.append(keys)
            lookup[test_case_id] = per_state

    return lookup


def _decode_json(value: Any) -> Any:
    if value is None or isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _allowed_keys(row: dict[str, Any], lookup: AllowedKeys | None) -> frozenset[str] | None:
    """
    The keys a result state may keep: those its initial state set, plus "flag".

    `lookup` is the prebuilt map from the test_cases table. A row carrying its
    own `initial_states` text is normalized from that instead, which is how a
    caller can hand `rows_to_arrow_table` a self-contained row.
    """
    state_index = row.get("state_index")
    if not isinstance(state_index, int) or state_index < 0:
        return None

    if lookup is not None:
        states = lookup.get(row.get("test_case_id"))
        if states is not None and state_index < len(states):
            return states[state_index]

    initial_states = _decode_json(row.get("initial_states"))
    if not isinstance(initial_states, list) or state_index >= len(initial_states):
        return None
    initial_state = initial_states[state_index]
    if not isinstance(initial_state, dict):
        return None
    return frozenset(initial_state) | {"flag"}


def _normalize_final_state(
    row: dict[str, Any], lookup: AllowedKeys | None = None
) -> Any:
    final_state = _decode_json(row.get("final_state"))
    if not isinstance(final_state, dict):
        return row.get("final_state")

    allowed_keys = _allowed_keys(row, lookup)
    if allowed_keys is None:
        return row.get("final_state")

    normalized = {
        key: value for key, value in final_state.items() if key in allowed_keys
    }
    return json.dumps(normalized, separators=(",", ":"))


def rows_to_arrow_table(
    rows: list[dict[str, Any]],
    schema: pa.Schema,
    lookup: AllowedKeys | None = None,
) -> pa.Table:
    """
    Convert psycopg dict rows into a PyArrow table with a fixed public schema.
    Missing columns are filled with None.
    """
    columns: dict[str, list[Any]] = {
        field.name: [] for field in schema
    }

    for row in rows:
        for field in schema:
            value = row.get(field.name)
            if field.name == "final_state":
                value = _normalize_final_state(row, lookup)

            # psycopg may return PostgreSQL arrays as lists already.
            # Ensure nullable list columns are normalized to [] where appropriate.
            if field.name in {"tags", "undefined_flags"} and value is None:
                value = []

            columns[field.name].append(value)

    arrays = [
        pa.array(columns[field.name], type=field.type)
        for field in schema
    ]

    return pa.Table.from_arrays(arrays, schema=schema)


# Rows are streamed through a server-side cursor and written in batches. The
# results table holds millions of rows whose states are JSON text, so
# materializing the whole result set exhausts memory before anything is
# written.
BATCH_ROWS = 50_000


def export_query(
    conn: psycopg.Connection,
    name: str,
    query: str,
    output_path: Path,
    compression: str,
    lookup: AllowedKeys | None = None,
) -> int:
    schema = SCHEMAS[name]
    total = 0
    writer = None

    # A named cursor keeps the result set on the server and fetches it in
    # itersize chunks.
    with conn.cursor(name=f"export_{name}", row_factory=dict_row) as cur:
        cur.itersize = BATCH_ROWS
        cur.execute(query)

        try:
            while True:
                rows = cur.fetchmany(BATCH_ROWS)
                if not rows:
                    break

                table = rows_to_arrow_table(rows, schema, lookup)
                if writer is None:
                    writer = pq.ParquetWriter(
                        output_path,
                        schema,
                        compression=compression,
                        version="2.6",
                        use_dictionary=True,
                        write_statistics=True,
                    )
                writer.write_table(table)
                total += table.num_rows
        finally:
            if writer is not None:
                writer.close()

    # An empty result still needs a readable file with the published schema.
    if writer is None:
        pq.write_table(
            pa.Table.from_arrays(
                [pa.array([], type=field.type) for field in schema], schema=schema
            ),
            output_path,
            compression=compression,
            version="2.6",
        )

    return total


def write_manifest(
    output_dir: Path,
    dataset_name: str,
    version: str,
    compression: str,
    row_counts: dict[str, int],
) -> None:
    manifest = {
        "dataset": dataset_name,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "format": "parquet",
        "compression": compression.lower(),
        "files": {
            "instructions": "instructions.parquet",
            "test_cases": "test_cases.parquet",
            "test_results": "test_results.parquet",
        },
        "row_counts": row_counts,
        "primary_keys": {
            "instructions": ["instruction_id"],
            "test_cases": ["test_case_id"],
            "test_results": ["test_case_id", "state_index"],
        },
        "foreign_keys": {
            "test_cases.instruction_id": "instructions.instruction_id",
            "test_results.test_case_id": "test_cases.test_case_id",
            "test_results.instruction_id": "instructions.instruction_id",
        },
        "json_columns": [
            "test_cases.initial_states",
            "test_results.final_state",
        ],
        "schemas": {
            table_name: [
                {
                    "name": field.name,
                    "type": str(field.type),
                    "nullable": field.nullable,
                }
                for field in schema
            ]
            for table_name, schema in SCHEMAS.items()
        },
    }

    manifest_path = output_dir / "manifest.json"

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def replace_latest(version_dir: Path, latest_dir: Path) -> None:
    tmp_latest = latest_dir.with_name(latest_dir.name + ".tmp")

    if tmp_latest.exists():
        shutil.rmtree(tmp_latest)

    shutil.copytree(version_dir, tmp_latest)

    if latest_dir.exists():
        shutil.rmtree(latest_dir)

    tmp_latest.rename(latest_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export PostgreSQL instruction test data to public Parquet files."
    )

    parser.add_argument(
        "--dsn",
        default=DEFAULT_DSN,
        help=f"PostgreSQL DSN. Defaults to {DEFAULT_DSN}.",
    )

    parser.add_argument(
        "--output-dir",
        default="export",
        help="Base output directory. Default: export",
    )

    parser.add_argument(
        "--dataset-name",
        default="instruction-test-results",
        help="Dataset name for manifest.json.",
    )

    parser.add_argument(
        "--version",
        default=date.today().isoformat(),
        help="Export version directory name. Default: today's date.",
    )

    parser.add_argument(
        "--compression",
        default="zstd",
        choices=["zstd", "snappy", "gzip", "brotli", "none"],
        help="Parquet compression codec. Default: zstd.",
    )

    parser.add_argument(
        "--no-latest",
        action="store_true",
        help="Do not update export/latest.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.dsn:
        raise SystemExit(
            "Missing PostgreSQL DSN. Pass --dsn or set DATABASE_URL."
        )

    compression = None if args.compression == "none" else args.compression

    base_dir = Path(args.output_dir)
    version_dir = base_dir / f"version={args.version}"
    latest_dir = base_dir / "latest"

    version_dir.mkdir(parents=True, exist_ok=True)

    row_counts: dict[str, int] = {}

    with psycopg.connect(args.dsn) as conn:
        # Use a repeatable-read transaction so all files reflect the same snapshot.
        conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;")

        # Only the results table needs the initial-state key sets, and they are
        # read once for the whole export rather than per result row.
        allowed_keys = build_allowed_keys(conn)

        for table_name, query in EXPORT_QUERIES.items():
            output_path = version_dir / f"{table_name}.parquet"

            count = export_query(
                conn=conn,
                name=table_name,
                query=query,
                output_path=output_path,
                compression=compression,
                lookup=allowed_keys if table_name == "test_results" else None,
            )

            row_counts[table_name] = count
            print(f"wrote {output_path} rows={count}")

        conn.execute("COMMIT;")

    write_manifest(
        output_dir=version_dir,
        dataset_name=args.dataset_name,
        version=args.version,
        compression=args.compression,
        row_counts=row_counts,
    )

    print(f"wrote {version_dir / 'manifest.json'}")

    if not args.no_latest:
        replace_latest(version_dir, latest_dir)
        print(f"updated {latest_dir}")


if __name__ == "__main__":
    main()
