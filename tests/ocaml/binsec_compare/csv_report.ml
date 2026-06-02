let field_names =
  [ "tool"; "test_case_id"; "state_index"; "instruction"; "opcode";
    "initial_state_json"; "expected_outcome"; "actual_outcome";
    "expected_exception"; "actual_exception"; "expected_state_json";
    "actual_state_json"; "diff_json"; "ignored_flags"; "mismatch_reason" ]

let escape value =
  if
    String.exists
      (function '"' | ',' | '\n' | '\r' -> true | _ -> false)
      value
  then "\"" ^ String.concat "\"\"" (String.split_on_char '"' value) ^ "\""
  else value

let write_row channel values =
  values |> List.map escape |> String.concat "," |> output_string channel;
  output_char channel '\n'

let open_writer path =
  let parent = Filename.dirname path in
  if not (String.equal parent ".") then
    ignore (Sys.command ("mkdir -p " ^ Filename.quote parent));
  let channel = open_out path in
  write_row channel field_names;
  channel

let option_string = Option.value ~default:""

let actual_state = function
  | Comparison.Normal state -> Some state
  | Comparison.Exception _ | Comparison.Backend_error _ -> None

let write_mismatch channel (row : Comparison.row) actual
    (comparison : Comparison.result) =
  let json value = Yojson.Safe.to_string value in
  write_row channel
    [ "binsec"; Int64.to_string row.Comparison.test_case_id;
      string_of_int row.state_index; row.instruction; row.opcode;
      json (State.to_json ~allowed_keys:State.input_keys row.initial_state);
      Comparison.outcome_class_to_string comparison.expected_outcome;
      Comparison.outcome_class_to_string comparison.actual_outcome;
      option_string comparison.expected_exception;
      option_string comparison.actual_exception;
      json
        (State.option_to_json ~allowed_keys:State.output_keys
           row.expected_final_state);
      json
        (State.option_to_json ~allowed_keys:State.output_keys
           (actual_state actual));
      json comparison.diff; String.concat "," comparison.ignored_flags;
      option_string comparison.mismatch_reason ]
