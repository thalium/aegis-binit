CREATE TABLE IF NOT EXISTS instructions (
    id   serial PRIMARY KEY,
    name text UNIQUE NOT NULL,
    url  text
);

CREATE TABLE IF NOT EXISTS instruction_undefined_flags (
    instruction_id int NOT NULL REFERENCES instructions(id) ON DELETE CASCADE,
    flag           text NOT NULL,
    PRIMARY KEY (instruction_id, flag)
);

CREATE TABLE IF NOT EXISTS test_cases (
    id             bigserial PRIMARY KEY,
    instruction    text UNIQUE NOT NULL,
    opcode         text NOT NULL,
    instruction_id int NOT NULL REFERENCES instructions(id) ON DELETE CASCADE,
    initial_states jsonb NOT NULL DEFAULT '[]'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_test_cases_instruction_id ON test_cases (instruction_id);

CREATE TABLE IF NOT EXISTS test_results (
    id             bigserial PRIMARY KEY,
    test_case_id   bigint NOT NULL REFERENCES test_cases(id) ON DELETE CASCADE,
    state_index    int NOT NULL,
    exception_kind text,
    final_state    jsonb,
    UNIQUE (test_case_id, state_index)
);

CREATE INDEX IF NOT EXISTS idx_test_results_test_case_id ON test_results (test_case_id);

CREATE TABLE IF NOT EXISTS instruction_tags (
    instruction_id int NOT NULL REFERENCES instructions(id) ON DELETE CASCADE,
    tag            text NOT NULL,
    PRIMARY KEY (instruction_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_instruction_tags ON instruction_tags (tag);
