# db

Local PostgreSQL storage and a read-only Flask visualizer for generated x86
instruction test cases and Aegis execution results.

## Start

From the repository root:

```bash
docker compose up --build -d
```

On a fresh named volume, PostgreSQL automatically executes
`db/schema.sql`. Both services bind to localhost:

- PostgreSQL: `postgresql://x86db:x86db@localhost:5432/x86db`
- Visualizer: <http://127.0.0.1:5000>

The visualizer intentionally has no mutation endpoints. Use the Python helpers
or reset the disposable development volume when data must be cleared.

## Reset

Delete the local database volume and recreate an empty schema:

```bash
docker compose down -v
docker compose up --build -d
```

## Populate

Install the generator dependencies and populate the database:

```bash
uv sync --extra generator
uv run --extra generator python generator/make_test_cases.py
```

The Python package is imported as `db`. Set `X86DB_DSN` to target a
non-default database.
