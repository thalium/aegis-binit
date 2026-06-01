# binit

Monorepo for generating x86 instruction test cases, storing them in PostgreSQL,
running them against Aegis, and browsing the results locally.

## Python setup

Install the Python project and all local tooling dependencies:

```bash
uv sync --all-extras
```

The shared PostgreSQL DSN defaults to:

```text
postgresql://x86db:x86db@localhost:5432/x86db
```

Override it with `X86DB_DSN` when needed. Keep local overrides in `.env`;
`.env.example` documents the expected variable.

## Database

Start PostgreSQL and the read-only visualizer:

```bash
docker compose up --build -d
```

Open <http://127.0.0.1:5000>. PostgreSQL listens only on
`127.0.0.1:5432`. See [`db/README.md`](db/README.md) for initialization,
reset, and validation details.

## Generate test _shapes_

Additional test shapes can be written to `generator/data/insn.json`

## Generate test _cases_

Populate a running local database from the test _shapes_ using :

```bash
uv run --extra generator python generator/make_test_cases.py
```

The generator will clear the db!

## Generating test _results_

Convert test _cases_ to test _results_ with aegis:

```bash
cd aegis && just run
```