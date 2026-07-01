# RFC: SQLite Schema for Instruction Test Cases and Execution Results

## Status

Draft

## Authors

TBD

## Summary

This RFC proposes a shared SQLite database schema for storing instruction test cases and execution results.

The database, referred to as **InsnDB**, is intended to centralize instruction input/output data produced by multiple projects.
It stores concrete instruction forms, generated initial machine states, execution results, exception information, and metadata about undefined flags.

The schema is designed around tuples of the form:

```text
(instruction, initial_state, final_state)
```

Each test case represents a concrete assembled instruction.
Each test case may contain multiple generated initial states.
Each execution result corresponds to one initial state.

## Motivation

Several projects currently generate and collect x86 instruction input/output data independently.
These projects may use different formats, different generators, different execution backends, and different conventions for representing machine state.

This makes it difficult to:

* compare results across projects;
* reuse generated test cases;
* aggregate execution results;
* detect inconsistencies between emulators, hardware, and formal models;
* build shared tooling around instruction semantics;
* track coverage of tested instructions.

A shared SQLite schema gives project authors a common storage and interchange target while remaining simple to distribute, copy, inspect, and version.

SQLite is preferred for this database because:

* it requires no server process;
* it is easy to share as a single file;
* it works well for local research tooling;
* it supports fast bulk reads and writes when used correctly;
* it avoids requiring every contributor to run PostgreSQL.

## Goals

The goals of this RFC are to define:

1. A shared SQLite schema for instruction test cases.
2. A shared representation for initial and final machine states.
3. A way to associate many generated states with one concrete instruction form.
4. A way to record execution results for each initial state.
5. A way to record exceptions during execution.
6. A way to record undefined flags for instruction families.
7. The expected semantics of each table and field.

## Non-goals

This RFC does not define:

1. A complete x86 instruction semantics model.
2. A universal emulator API.
3. A canonical instruction generator.
4. A complete memory model for all x86 instructions.
5. A benchmark format for evaluating tools.
6. A replacement for project-specific local databases.
7. A final long-term schema for every possible architecture or execution mode.

## Terminology

### Instruction family

An instruction family is a canonical instruction name or mnemonic, such as:

```text
ADD
SUB
MOV
XOR
```

Instruction families are stored in the `instructions` table.

### Concrete instruction

A concrete instruction is a specific assembly string generated for testing, such as:

```text
add rax, rbx
mov rax, [rbx]
xor ecx, ecx
```

Concrete instructions are stored in the `test_cases.instruction` field.

### Initial state

An initial state is a machine-state snapshot before executing a concrete instruction.

It may include register values, flag values, and memory-related values.

Example:

```json
{
  "rax": 1,
  "rbx": 123,
  "rcx": 5,
  "rdx": 7,
  "flag": 42
}
```

Unspecified fields should all be zeroed.

### Final state

A final state is a machine-state snapshot after executing a concrete instruction.

Example:

```json
{
  "rax": 123,
  "rbx": 123,
  "rcx": 7,
  "rdx": 9,
  "flag": 64
}
```

Unspecified fields should zero.

### State index

A state index identifies which initial state inside a test case was executed.

`state_index` is zero-based and refers to the position of the state object inside the `test_cases.initial_states` JSON array.

Example:

```json
[
  { "rax": 0, "rbx": 1, "flag": 0 },
  { "rax": 5, "rbx": 7, "flag": 0 }
]
```

In this example:

```text
state_index = 0
```

refers to the first object: `{ "rax": 0, "rbx": 1, "flag": 0 }` , and:

```text
state_index = 1
```

refers to the second object: `{ "rax": 5, "rbx": 7, "flag": 0 }`.

## Database configuration

Implementations should read the database path from:

```text
X86DB_PATH
```

If unset, implementations should default to:

```text
./x86db.sqlite
```

Implementations may also support a SQLite URI, but the canonical configuration variable is `X86DB_PATH`.

## Schema

```sql
PRAGMA foreign_keys = ON;

BEGIN TRANSACTION;

-- ── Instructions ───────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS instructions (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    url  TEXT
);

CREATE TABLE IF NOT EXISTS instruction_undefined_flags (
    instruction_id INTEGER NOT NULL
        REFERENCES instructions(id)
        ON DELETE CASCADE,

    flag TEXT NOT NULL,

    PRIMARY KEY (instruction_id, flag),

    CHECK (flag IN ('OF', 'SF', 'ZF', 'AF', 'CF', 'PF'))
);

-- ── Test cases ─────────────────────────────────────────────────────
--
-- initial_states is a JSON array of state objects.
--
-- Example:
--
-- [
--   {"rax":0,"rbx":123,"rcx":0,"rdx":0,"flag":0},
--   {"rax":5,"rbx":10,"rcx":0,"rdx":0,"flag":0}
-- ]
--
-- Memory-bearing cases may include flat keys such as:
--
--   mem0_value
--
-- The generated register values and operand text determine the
-- effective address.

CREATE TABLE IF NOT EXISTS test_cases (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,

    instruction    TEXT NOT NULL,
    opcode         TEXT NOT NULL,

    instruction_id INTEGER NOT NULL
        REFERENCES instructions(id)
        ON DELETE CASCADE,

    status         TEXT,

    initial_states TEXT NOT NULL DEFAULT '[]',

    CHECK (json_valid(initial_states)),
    CHECK (json_type(initial_states) = 'array'),

    CHECK (
        status IS NULL
        OR status = 'OK'
        OR status LIKE 'ERR:%'
    ),

    UNIQUE (instruction, opcode)
);

CREATE INDEX IF NOT EXISTS idx_test_cases_instruction_id
ON test_cases (instruction_id);

CREATE INDEX IF NOT EXISTS idx_test_cases_status
ON test_cases (status);

CREATE INDEX IF NOT EXISTS idx_test_cases_err
ON test_cases (id)
WHERE status LIKE 'ERR:%';

-- ── Test results ───────────────────────────────────────────────────
--
-- One row per (test_case, state_index) execution.
--
-- final_state is a JSON object containing register and flag values
-- after execution.
--
-- final_state is NULL when exception_kind IS NOT NULL.

CREATE TABLE IF NOT EXISTS test_results (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,

    test_case_id   INTEGER NOT NULL
        REFERENCES test_cases(id)
        ON DELETE CASCADE,

    state_index    INTEGER NOT NULL,

    exception_kind TEXT,

    final_state    TEXT,

    CHECK (state_index >= 0),

    CHECK (
        final_state IS NULL
        OR json_valid(final_state)
    ),

    CHECK (
        final_state IS NULL
        OR json_type(final_state) = 'object'
    ),

    CHECK (
        (exception_kind IS NULL AND final_state IS NOT NULL)
        OR
        (exception_kind IS NOT NULL AND final_state IS NULL)
    ),

    UNIQUE (test_case_id, state_index)
);

CREATE INDEX IF NOT EXISTS idx_test_results_test_case_id
ON test_results (test_case_id);

COMMIT;
```

## Table semantics

### `instructions`

The `instructions` table stores canonical instruction families.

| Column | Meaning                                   |
| ------ | ----------------------------------------- |
| `id`   | Internal numeric identifier.              |
| `name` | Canonical instruction family or mnemonic. |
| `url`  | Optional documentation URL.               |

Example rows:

```text
ADD
SUB
MOV
XOR
```

The `name` field must be unique.

### `instruction_undefined_flags`

The `instruction_undefined_flags` table records which flags are undefined for an instruction family.

| Column           | Meaning                         |
| ---------------- | ------------------------------- |
| `instruction_id` | Reference to `instructions.id`. |
| `flag`           | Undefined flag name.            |

Valid flag values are:

```text
OF
SF
ZF
AF
CF
PF
```

This table is used for instruction-level metadata. It does not describe the observed flag value for a specific execution result.

### `test_cases`

The `test_cases` table stores concrete instruction forms and their generated initial states.

| Column           | Meaning                                            |
| ---------------- | -------------------------------------------------- |
| `id`             | Internal numeric identifier.                       |
| `instruction`    | Concrete assembly instruction string.              |
| `opcode`         | Assembled instruction bytes, encoded as hex text.  |
| `instruction_id` | Reference to the corresponding instruction family. |
| `status`         | Workflow status for the test case.                 |
| `initial_states` | JSON array of generated initial state objects.     |

Example `instruction` values:

```text
add rax, rbx
mov rax, [rbx]
xor ecx, ecx
```

Example `opcode` value:

```text
4801d8
```

Example `initial_states` value:

```json
[
  {
    "rax": 0,
    "rbx": 123,
    "rcx": 0,
    "rdx": 0,
    "flag": 0
  }
]
```

The pair:

```text
(instruction, opcode)
```

must be unique.

This allows the same instruction family to have many concrete test cases while avoiding duplicate assembled forms.

### `test_results`

The `test_results` table stores execution results.

Each row corresponds to one execution of one initial state from one test case.

| Column           | Meaning                                               |
| ---------------- | ----------------------------------------------------- |
| `id`             | Internal numeric identifier.                          |
| `test_case_id`   | Reference to `test_cases.id`.                         |
| `state_index`    | Zero-based index into `test_cases.initial_states`.    |
| `exception_kind` | Exception identifier, or `NULL` for normal execution. |
| `final_state`    | JSON object describing the final machine state.       |

A normal execution has:

```text
exception_kind = NULL
final_state != NULL
```

An exceptional execution has:

```text
exception_kind != NULL
final_state = NULL
```

The pair:

```text
(test_case_id, state_index)
```

must be unique.

This prevents multiple conflicting results for the same initial state in the same test case.

## JSON state format

The schema stores machine states as JSON text.

SQLite does not have a dedicated `jsonb` column type. JSON values are stored as `TEXT` and validated with `json_valid`.

### Required properties

This RFC does not yet require a fixed set of keys for every state object.

However, all projects should use consistent lowercase register names where possible.

Example:

```json
{
  "rax": 0,
  "rbx": 123,
  "rcx": 0,
  "rdx": 0,
  "flag": 0
}
```

### Register names

Register keys should use lowercase names.

Examples:

```text
rax
rbx
rcx
rdx
rsi
rdi
rsp
rbp
r8
r9
r10
r11
r12
r13
r14
r15
```

### Flags

The current schema represents flags using a combined field:

```text
flag
```

The exact bit-level encoding of this field must be defined by the producing and consuming tools.

A future schema revision may split flags into explicit fields such as:

```text
OF
SF
ZF
AF
CF
PF
```

### Memory-bearing cases

Memory-bearing cases may include flat memory keys such as:

```text
mem0_value
```

The effective address is determined by the generated register values and the concrete operand text.

Example:

```json
{
  "rax": 0,
  "rbx": 4096,
  "flag": 0,
  "mem0_value": 123
}
```

This RFC does not yet define a complete memory model. Contributors should document any memory-related keys they emit.

## Status values

The `test_cases.status` field is used to track workflow state.

Allowed values are:

```text
NULL
OK
ERR:<message>
```

Meaning:

| Value           | Meaning                                                             |
| --------------- | ------------------------------------------------------------------- |
| `NULL`          | No workflow status has been set.                                    |
| `OK`            | The test case was generated or processed successfully.              |
| `ERR:<message>` | The test case failed generation, assembly, execution, or ingestion. |

Examples:

```text
OK
ERR: assembly failed
ERR: unsupported operand form
```

## Exception values

The `test_results.exception_kind` field records exceptions that occur during execution.

Examples may include:

```text
UD
GP
PF
DE
```

The exact set of exception identifiers is not finalized by this RFC.

When `exception_kind` is non-NULL, `final_state` must be NULL.

## Import and export format

Although the canonical storage target is SQLite, projects should exchange data using JSON or JSONL when direct database writes are not practical.

A suggested JSONL record format is:

```json
{
  "instruction_family": "ADD",
  "instruction": "add rax, rbx",
  "opcode": "4801d8",
  "initial_states": [
    {
      "rax": 0,
      "rbx": 123,
      "rcx": 0,
      "rdx": 0,
      "flag": 0
    }
  ],
  "results": [
    {
      "state_index": 0,
      "exception_kind": null,
      "final_state": {
        "rax": 123,
        "rbx": 123,
        "rcx": 0,
        "rdx": 0,
        "flag": 0
      }
    }
  ]
}
```

This allows tools to exchange test data without requiring every producer to write directly to SQLite.

## Ingestion rules

When ingesting data:

1. Insert or reuse the instruction family in `instructions`.
2. Insert or reuse undefined flag metadata in `instruction_undefined_flags`.
3. Insert the concrete test case into `test_cases`.
4. Store generated initial states as a JSON array in `test_cases.initial_states`.
5. Insert one row into `test_results` for each executed initial state.
6. Use `state_index` to associate a result with the corresponding initial state.

Implementations must enable foreign key enforcement before modifying the database:

```sql
PRAGMA foreign_keys = ON;
```

## Bulk write recommendations

SQLite can support fast bulk ingestion if writes are batched.

Implementations should:

1. Use explicit transactions.
2. Avoid one transaction per inserted row.
3. Use prepared statements.
4. Enable foreign keys.
5. Consider WAL mode for concurrent read-heavy workflows.

Suggested setup:

```sql
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
```

## Open questions

1. Should `initial_states` remain a JSON array, or should initial states be normalized into a separate table?
2. Should `status` be split into `status` and `error_message`?
3. Should result provenance be added, such as executor name, executor version, CPU model, and execution backend?
4. Should test case provenance be added, such as generator name, generator version, source project, and random seed?
5. Should flags remain encoded in a combined `flag` field, or be represented as individual fields?
6. Should memory be represented using flat keys such as `mem0_value`, or should there be a structured memory object?
7. Should the schema include architecture mode, such as `x86_64`, `x86_32`, or `x86_16`?
8. Should the schema support multiple execution results for the same initial state from different backends?
9. Should the schema define a stable enum for `exception_kind`?
10. Should schema versioning be represented inside the database?

## Possible future revision

A future revision may add provenance fields:

```sql
ALTER TABLE test_cases ADD COLUMN source_project TEXT;
ALTER TABLE test_cases ADD COLUMN generator_name TEXT;
ALTER TABLE test_cases ADD COLUMN generator_version TEXT;
ALTER TABLE test_cases ADD COLUMN seed INTEGER;
ALTER TABLE test_cases ADD COLUMN created_at TEXT;

ALTER TABLE test_results ADD COLUMN executor_name TEXT;
ALTER TABLE test_results ADD COLUMN executor_version TEXT;
ALTER TABLE test_results ADD COLUMN cpu_vendor TEXT;
ALTER TABLE test_results ADD COLUMN cpu_model TEXT;
ALTER TABLE test_results ADD COLUMN executed_at TEXT;
```

A future revision may also normalize initial states:

```sql
CREATE TABLE test_case_states (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    test_case_id  INTEGER NOT NULL
        REFERENCES test_cases(id)
        ON DELETE CASCADE,

    state_index   INTEGER NOT NULL,
    initial_state TEXT NOT NULL,

    CHECK (state_index >= 0),
    CHECK (json_valid(initial_state)),
    CHECK (json_type(initial_state) = 'object'),

    UNIQUE (test_case_id, state_index)
);
```

This would make individual states easier to query and update, but may reduce the simplicity of bulk insertion.

## Compatibility

This RFC defines the initial SQLite schema for x86db.

Breaking changes to table names, column names, or field semantics should require a new RFC or explicit schema revision.

Non-breaking additions may include:

* new nullable columns;
* new indexes;
* new metadata tables;
* new optional JSON keys;
* additional documentation for existing fields.

## Decision

Adopt SQLite as the canonical database format for x86db and use the schema defined in this RFC as the initial shared storage format for instruction test cases and execution results.
