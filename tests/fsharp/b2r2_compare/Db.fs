namespace B2R2Compare

open System
open Npgsql

module Db =
  let private noCommandTimeout = 0

  let private normalizeDsn (dsn: string) =
    if dsn.StartsWith("postgresql://", StringComparison.OrdinalIgnoreCase)
       || dsn.StartsWith("postgres://", StringComparison.OrdinalIgnoreCase) then
      let uri = Uri dsn
      let userInfo = uri.UserInfo.Split(':', 2)
      let username = Uri.UnescapeDataString userInfo[0]
      let password =
        if userInfo.Length > 1 then Uri.UnescapeDataString userInfo[1] else ""
      let database = uri.AbsolutePath.TrimStart('/')
      $"Host={uri.Host};Port={uri.Port};Username={username};Password={password};Database={database}"
    else dsn

  let defaultDsn =
    match Environment.GetEnvironmentVariable "X86DB_DSN" with
    | null | "" -> "Host=localhost;Port=5432;Username=x86db;Password=x86db;Database=x86db"
    | dsn -> normalizeDsn dsn

  let private scalarWhere = """
    NOT EXISTS (
      SELECT 1
      FROM instruction_tags dataset_it
      WHERE dataset_it.instruction_id = tc.instruction_id
        AND dataset_it.tag = 'avx'
    )
  """

  let countExpectationRows options =
    match options.LimitStates with
    | Some limit -> limit
    | None ->
      use conn = new NpgsqlConnection(options.Dsn)
      conn.Open()
      let sql =
        match options.SampleStatesPerCase with
        | None ->
          $"""
          SELECT COALESCE(SUM(jsonb_array_length(tc.initial_states)), 0)
          FROM test_cases tc
          WHERE {scalarWhere}
          """
        | Some _ ->
          $"""
          SELECT COALESCE(SUM(LEAST(jsonb_array_length(tc.initial_states), @sample_limit)), 0)
          FROM test_cases tc
          WHERE {scalarWhere}
          """
      use cmd = new NpgsqlCommand(sql, conn)
      cmd.CommandTimeout <- noCommandTimeout
      options.SampleStatesPerCase
      |> Option.iter (fun limit -> cmd.Parameters.AddWithValue("@sample_limit", limit) |> ignore)
      Convert.ToInt32(cmd.ExecuteScalar())

  let iterExpectationRows options =
    seq {
      use conn = new NpgsqlConnection(options.Dsn)
      conn.Open()
      let sampledStatesSql =
        match options.SampleStatesPerCase with
        | None -> """
          SELECT
            (elem.ordinality - 1)::int AS state_index,
            elem.value AS initial_state
          FROM jsonb_array_elements(tc.initial_states) WITH ORDINALITY AS elem(value, ordinality)
          """
        | Some _ -> """
          SELECT
            sampled_idx.state_index,
            tc.initial_states -> sampled_idx.state_index AS initial_state
          FROM (
            SELECT gs.state_index
            FROM generate_series(0, jsonb_array_length(tc.initial_states) - 1) AS gs(state_index)
            ORDER BY md5(tc.id::text || ':' || gs.state_index::text || ':0'), gs.state_index
            LIMIT @sample_limit
          ) AS sampled_idx
          """
      let sql =
        let testCaseLimitSql =
          match options.LimitStates with
          | Some _ -> "LIMIT @test_case_limit"
          | None -> ""
        $"""
        WITH candidate_test_cases AS (
          SELECT tc.*
          FROM test_cases tc
          WHERE {scalarWhere}
          ORDER BY tc.instruction_id, tc.id
          {testCaseLimitSql}
        ),
        undefined_flags AS (
          SELECT instruction_id, array_agg(flag ORDER BY flag) AS undefined_flags
          FROM instruction_undefined_flags
          GROUP BY instruction_id
        )
        SELECT
          tc.id AS test_case_id,
          tc.instruction_id,
          tc.instruction,
          tc.opcode,
          jsonb_array_length(tc.initial_states) AS total_states,
          COUNT(*) OVER (PARTITION BY tc.id) AS selected_states,
          (ROW_NUMBER() OVER (PARTITION BY tc.id ORDER BY sampled_states.state_index) - 1)::int AS selected_state_index,
          sampled_states.state_index,
          sampled_states.initial_state::text AS initial_state,
          tr.final_state::text AS expected_final_state,
          tr.exception_kind AS expected_exception_kind,
          COALESCE(uf.undefined_flags, ARRAY[]::text[]) AS undefined_flags
        FROM candidate_test_cases tc
        JOIN LATERAL (
          {sampledStatesSql}
        ) AS sampled_states ON TRUE
        LEFT JOIN test_results tr
          ON tr.test_case_id = tc.id
         AND tr.state_index = sampled_states.state_index
        LEFT JOIN undefined_flags uf
          ON uf.instruction_id = tc.instruction_id
        ORDER BY
          tc.instruction_id,
          CASE
            WHEN POSITION('[' IN tc.instruction) = 0
             AND NOT (sampled_states.initial_state ? 'mem0_value')
            THEN 0
            ELSE 1
          END,
          tc.id,
          state_index
        """
      use cmd = new NpgsqlCommand(sql, conn)
      cmd.CommandTimeout <- noCommandTimeout
      options.SampleStatesPerCase
      |> Option.iter (fun limit -> cmd.Parameters.AddWithValue("@sample_limit", limit) |> ignore)
      options.LimitStates
      |> Option.iter (fun limit -> cmd.Parameters.AddWithValue("@test_case_limit", limit) |> ignore)
      use reader = cmd.ExecuteReader()
      while reader.Read() do
        yield
          { TestCaseId = reader.GetInt64(0)
            InstructionId = reader.GetInt32(1)
            Instruction = reader.GetString(2)
            Opcode = reader.GetString(3)
            TotalStates = reader.GetInt32(4)
            SelectedStates = reader.GetInt32(5)
            SelectedStateIndex = reader.GetInt32(6)
            StateIndex = reader.GetInt32(7)
            InitialState = reader.GetString(8) |> StateJson.parseState
            ExpectedFinalState =
              if reader.IsDBNull(9) then None
              else reader.GetString(9) |> StateJson.parseState |> Some
            ExpectedExceptionKind =
              if reader.IsDBNull(10) then None else reader.GetString(10) |> Some
            UndefinedFlags = reader.GetFieldValue<string[]>(11) |> Array.toList }
    }
