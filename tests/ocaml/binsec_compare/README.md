# Binsec comparison

This directory contains a standalone OCaml tool that replays Aegis x86 scalar
test results through [Binsec](https://binsec.github.io/) and writes mismatches
to a CSV file.

## Prerequisites

Install `opam`, a C build toolchain, `pkg-config`, GMP development headers, and
PostgreSQL `libpq` development headers. The OCaml PostgreSQL package needs the
`libpq` headers at build time.

<!-- On Fedora, use the matching `libpq5-devel` package -->

The opam dependencies include `unisim_archisec`, which Binsec needs to decode
x86-64 instructions.

## Set up an opam switch

Create a project-local OCaml 4.14 switch and install the tool dependencies:

```bash
opam update
cd tests/ocaml/binsec_compare
opam switch create . 4.14.2 --deps-only --with-test
eval "$(opam env)"
cd ../../..
```

## Run the unit tests

The unit tests exercise the comparison logic and Binsec runner without a
PostgreSQL database:

```bash
opam exec --switch ./tests/ocaml/binsec_compare -- \
  dune runtest --root tests/ocaml/binsec_compare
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
opam exec --switch ./tests/ocaml/binsec_compare -- \
  dune exec --root tests/ocaml/binsec_compare ./main.exe -- --limit-states 1
```

Run a sampled comparison:

```bash
opam exec --switch ./tests/ocaml/binsec_compare -- \
  dune exec --root tests/ocaml/binsec_compare ./main.exe -- --sample-states-per-case 10
```

Pass `--ignore-af` to always exclude the auxiliary-carry flag from state
comparisons, including rows where the database does not mark `AF` as undefined:

```bash
opam exec --switch ./tests/ocaml/binsec_compare -- \
  dune exec --root tests/ocaml/binsec_compare ./main.exe -- --ignore-af --sample-states-per-case 10
```

The database connection defaults to:

```text
postgresql://x86db:x86db@localhost:5432/x86db
```

Set `X86DB_DSN` or pass `--dsn` to use another database. By default, mismatches
are written to `candidates/binsec_mismatches.csv`. Use `--help` to list the
available filters and output options:

```bash
opam exec --switch ./tests/ocaml/binsec_compare -- \
  dune exec --root tests/ocaml/binsec_compare ./main.exe -- --help
```
