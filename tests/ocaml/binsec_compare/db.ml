type options = {
  dsn : string;
  instruction_like : string option;
  test_case_ids : int64 list;
  sample_states_per_case : int option;
  sample_seed : int;
}

let scalar_where = {|
  NOT EXISTS (
    SELECT 1
    FROM instruction_tags dataset_it
    WHERE dataset_it.instruction_id = tc.instruction_id
      AND dataset_it.tag = 'avx'
  )
|}

let add_filter conditions params condition value =
  (conditions @ [ condition (List.length params + 1) ], params @ [ value ])

let filters options =
  let conditions = [ scalar_where ] in
  let params = [] in
  let conditions, params =
    match options.instruction_like with
    | None -> (conditions, params)
    | Some like ->
        add_filter conditions params
          (fun index ->
            Format.sprintf "(tc.instruction ILIKE $%d OR tc.opcode ILIKE $%d)"
              index index)
          ("%" ^ like ^ "%")
  in
  match options.test_case_ids with
  | [] -> (conditions, params)
  | ids ->
      add_filter conditions params
        (fun index -> Format.sprintf "tc.id = ANY($%d::bigint[])" index)
        ("{" ^ String.concat "," (List.map Int64.to_string ids) ^ "}")

let where_clause options =
  let conditions, params = filters options in
  (String.concat "\n  AND " conditions, params)

let connect dsn = new Postgresql.connection ~conninfo:dsn ()

let exec ?(params = []) (conn : Postgresql.connection) query =
  conn#exec ~expect:[ Postgresql.Tuples_ok ] ~params:(Array.of_list params) query

let get_value result row column =
  if result#getisnull row column then None else Some (result#getvalue row column)

let required result row column =
  match get_value result row column with
  | Some value -> value
  | None -> invalid_arg (Format.sprintf "unexpected null in column %d" column)

let int result row column = required result row column |> int_of_string
let int64 result row column = required result row column |> Int64.of_string

let string_array result row column =
  match get_value result row column with
  | None | Some "{}" -> []
  | Some value ->
      let len = String.length value in
      if len < 2 || value.[0] <> '{' || value.[len - 1] <> '}' then
        invalid_arg ("invalid PostgreSQL text array: " ^ value);
      String.sub value 1 (len - 2) |> String.split_on_char ','

let parse_row result index =
  {
    Comparison.test_case_id = int64 result index 0;
    instruction_id = int result index 1;
    instruction = required result index 2;
    opcode = required result index 3;
    total_states = int result index 4;
    selected_states = int result index 5;
    selected_state_index = int result index 6;
    state_index = int result index 7;
    initial_state = required result index 8 |> State.of_json_string;
    expected_final_state =
      get_value result index 9 |> Option.map State.of_json_string;
    expected_exception_kind = get_value result index 10;
    undefined_flags = string_array result index 11;
  }

let count_rows options =
  let where, params = where_clause options in
  let query, params =
    match options.sample_states_per_case with
    | None ->
        ( Format.sprintf
            {|
SELECT COUNT(*)
FROM test_cases tc
JOIN LATERAL jsonb_array_elements(tc.initial_states) AS state_elem(value)
  ON TRUE
WHERE %s
|}
            where,
          params )
    | Some limit ->
        let index = List.length params + 1 in
        ( Format.sprintf
            {|
SELECT COALESCE(SUM(LEAST(jsonb_array_length(tc.initial_states), $%d::int)), 0)
FROM test_cases tc
WHERE %s
|}
            index where,
          params @ [ string_of_int limit ] )
  in
  let conn = connect options.dsn in
  Fun.protect
    ~finally:(fun () -> conn#finish)
    (fun () ->
      let result = exec ~params conn query in
      int result 0 0)

let sampled_states_sql options params =
  match options.sample_states_per_case with
  | None ->
      ( {|
SELECT
  (elem.ordinality - 1)::int AS state_index,
  elem.value AS initial_state
FROM jsonb_array_elements(tc.initial_states) WITH ORDINALITY AS elem(value, ordinality)
|},
        params )
  | Some limit ->
      let seed_index = List.length params + 1 in
      let limit_index = seed_index + 1 in
      ( Format.sprintf
          {|
SELECT
  sampled_idx.state_index,
  tc.initial_states -> sampled_idx.state_index AS initial_state
FROM (
  SELECT gs.state_index
  FROM generate_series(0, jsonb_array_length(tc.initial_states) - 1) AS gs(state_index)
  ORDER BY md5(tc.id::text || ':' || gs.state_index::text || ':' || $%d::text), gs.state_index
  LIMIT $%d::int
) AS sampled_idx
|}
          seed_index limit_index,
        params @ [ string_of_int options.sample_seed; string_of_int limit ] )

let rows_query options =
  let where, params = where_clause options in
  let sampled_states, params = sampled_states_sql options params in
  ( Format.sprintf
      {|
WITH undefined_flags AS (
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
FROM test_cases tc
JOIN LATERAL (
  %s
) AS sampled_states ON TRUE
LEFT JOIN test_results tr
  ON tr.test_case_id = tc.id
 AND tr.state_index = sampled_states.state_index
LEFT JOIN undefined_flags uf
  ON uf.instruction_id = tc.instruction_id
WHERE %s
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
|}
      sampled_states where,
    params )

let iter_rows ?(batch_size = 2000) options f =
  let query, params = rows_query options in
  let conn = connect options.dsn in
  Fun.protect
    ~finally:(fun () -> conn#finish)
    (fun () ->
      ignore (conn#exec ~expect:[ Postgresql.Command_ok ] "BEGIN");
      Fun.protect
        ~finally:(fun () ->
          ignore (conn#exec ~expect:[ Postgresql.Command_ok ] "ROLLBACK"))
        (fun () ->
          ignore
            (conn#exec ~expect:[ Postgresql.Command_ok ]
               ~params:(Array.of_list params)
               ("DECLARE binsec_compare_rows NO SCROLL CURSOR FOR " ^ query));
          let rec loop () =
            let result =
              conn#exec ~expect:[ Postgresql.Tuples_ok ]
                (Format.sprintf
                   "FETCH FORWARD %d FROM binsec_compare_rows" batch_size)
            in
            let count = result#ntuples in
            for index = 0 to count - 1 do
              f (parse_row result index)
            done;
            if count = batch_size then loop ()
          in
          loop ()))
