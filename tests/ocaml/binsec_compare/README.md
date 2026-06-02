# Binsec comparison

This directory contains a standalone OCaml tool that replays Aegis x86 scalar
test results through [Binsec](https://binsec.github.io/) and writes mismatches
to a CSV file.

## Prerequisites

Install `opam`, a C build toolchain, `pkg-config`, GMP development headers, and
PostgreSQL `libpq` development headers. The OCaml PostgreSQL package needs the
`libpq` headers at build time.

On Fedora with PGDG `libpq5` installed, use the matching `libpq5-devel` package
instead of the Fedora `libpq-devel` package.

## Set up an opam switch

Create a project-local OCaml 4.14 switch and install the tool dependencies:

```bash
cd tests/ocaml/binsec_compare
opam switch create . 4.14.2
eval "$(opam env)"
opam install . --deps-only --with-test
cd ../../..
```

If an appropriate opam switch is already active, only install the dependencies
from the repository root:

```bash
opam install ./tests/ocaml/binsec_compare --deps-only --with-test
```

## Run the unit tests

The unit tests exercise the comparison logic and Binsec runner without a
PostgreSQL database:

```bash
opam exec -- dune runtest --root tests/ocaml/binsec_compare
```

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
opam exec -- dune exec --root tests/ocaml/binsec_compare binsec-compare -- --limit-states 1
```

Run a sampled comparison:

```bash
opam exec -- dune exec --root tests/ocaml/binsec_compare binsec-compare -- --sample-states-per-case 10
```

The database connection defaults to:

```text
postgresql://x86db:x86db@localhost:5432/x86db
```

Set `X86DB_DSN` or pass `--dsn` to use another database. By default, mismatches
are written to `candidates/binsec_mismatches.csv`. Use `--help` to list the
available filters and output options:

```bash
opam exec -- dune exec --root tests/ocaml/binsec_compare binsec-compare -- --help
```
