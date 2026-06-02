# B2R2 comparison

This directory contains a standalone F# tool that replays Aegis x86 scalar
test results through [B2R2](https://github.com/B2R2-org/B2R2) and writes
mismatches to a CSV file. It uses published NuGet packages, so a local B2R2
checkout is not required.

## Prerequisites

Install the .NET 10 SDK. Restore the NuGet packages and build the tool from the
repository root:

```bash
dotnet restore tests/fsharp/b2r2_compare/B2R2Compare.fsproj
dotnet build tests/fsharp/b2r2_compare/B2R2Compare.fsproj --no-restore
```

There is currently no separate unit-test project. The build command verifies
the standalone executable.

## Run the comparison

The executable reads Aegis results from PostgreSQL. From the repository root,
start PostgreSQL, populate test cases, and run Aegis before invoking the tool:

```bash
docker compose up --build -d
uv sync --extra generator
uv run --extra generator python generator/make_test_cases.py
cd aegis && just run
cd ..
```

Run one row as a smoke test:

```bash
dotnet run --project tests/fsharp/b2r2_compare -- --limit-states 1
```

Run a sampled comparison:

```bash
dotnet run --project tests/fsharp/b2r2_compare -- --sample-states-per-case 10
```

The database connection defaults to:

```text
postgresql://x86db:x86db@localhost:5432/x86db
```

Set `X86DB_DSN` or pass `--dsn` to use another database. PostgreSQL URI and
Npgsql connection-string formats are both supported. By default, mismatches
are written to `candidates/b2r2_mismatches.csv`. Use `--help` to list the
available options:

```bash
dotnet run --project tests/fsharp/b2r2_compare -- --help
```
