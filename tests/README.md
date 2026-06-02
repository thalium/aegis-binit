# Language tools

This directory groups tools that replay Aegis x86 test results through other
implementations. The Python tooling is an installed CLI package, not a pytest
suite.

## Python lifter comparison

Install one backend extra from the repository root:

```bash
uv sync --extra lifter-unicorn
```

Available extras:

| Extra            | Backend      | Additional requirement                 |
| ---------------- | ------------ | -------------------------------------- |
| `lifter-angr`    | angr         | none                                   |
| `lifter-miasm`   | Miasm        | none                                   |
| `lifter-radare2` | radare2 ESIL | the `radare2` binary must be on `PATH` |
| `lifter-triton`  | Triton       | none                                   |
| `lifter-unicorn` | Unicorn      | none                                   |

Each extra also installs `tqdm` for progress display. The CLI still works
without `tqdm` when the package is installed manually.

Start PostgreSQL and populate Aegis results before comparing a backend. The CLI
uses `X86DB_DSN` when set and otherwise connects to:

```text
postgresql://x86db:x86db@localhost:5432/x86db
```

Run a sampled comparison:

```bash
uv run lifter-compare --tool unicorn --sample-states-per-case 10
```

Use `uv run lifter-compare --help` for filters and output options. By default,
the command writes mismatches to `candidates/<backend>_mismatches.csv`. The
`candidates/` directory is generated output and is ignored by Git.

Backend-local diagnostics remain beside their adapters under
`tests/python/lifter_compare/backends/`, including the angr reproduction script
and Miasm behavior notes. Missing or incompatible backend dependencies are
reported as backend errors in the comparison CSV.

## B2R2 comparison

The B2R2 comparison tool is a standalone F# executable. It uses published NuGet
packages, so a local B2R2 checkout is not required.

Restore and build it from the repository root:

```bash
dotnet restore tests/fsharp/b2r2_compare/B2R2Compare.fsproj
dotnet build tests/fsharp/b2r2_compare/B2R2Compare.fsproj --no-restore
```

See [`fsharp/b2r2_compare/README.md`](fsharp/b2r2_compare/README.md) for the
prerequisites and database preparation steps.

Run a sampled comparison:

```bash
dotnet run --project tests/fsharp/b2r2_compare -- --sample-states-per-case 10
```

Use `--limit-states 1` for a quick smoke run. The tool reads `X86DB_DSN` when
set, otherwise connects to the same local PostgreSQL database as the Python
tool. By default, mismatches are written to
`candidates/b2r2_mismatches.csv`.

## Binsec comparison

The Binsec comparison tool is a standalone OCaml executable. It reads test rows
directly from PostgreSQL and replays the scalar state surface through Binsec:
`rax`, `rbx`, `rcx`, `rdx`, `r8`, `r9`, `rbp`, `rsp`, arithmetic flags, and the
optional scratch-memory value.

Create the project-local opam switch as described in
[`ocaml/binsec_compare/README.md`](ocaml/binsec_compare/README.md), then run the
unit tests from the repository root:

```bash
opam exec --switch ./tests/ocaml/binsec_compare -- \
  dune runtest --root tests/ocaml/binsec_compare
```

The OCaml PostgreSQL binding needs `libpq` development headers. On Fedora with
PGDG `libpq5` installed, use the matching `libpq5-devel` package instead of the
Fedora `libpq-devel` package.

The detailed README also covers existing-switch dependency updates and database
preparation.

Run a sampled comparison:

```bash
opam exec --switch ./tests/ocaml/binsec_compare -- \
  dune exec --root tests/ocaml/binsec_compare ./main.exe -- --sample-states-per-case 10
```

Use `--limit-states 1` for a quick smoke run and `--help` for filters and output
options. The tool reads `X86DB_DSN` when set, otherwise connects to the same
local PostgreSQL database as the other comparison tools. By default, mismatches
are written to `candidates/binsec_mismatches.csv`.
