module String_set = Set.Make (String)

type row = {
  test_case_id : int64;
  instruction_id : int;
  instruction : string;
  opcode : string;
  state_index : int;
  initial_state : State.t;
  expected_final_state : State.t option;
  expected_exception_kind : string option;
  undefined_flags : string list;
  total_states : int;
  selected_states : int;
  selected_state_index : int;
}

type outcome =
  | Normal of State.t
  | Exception of string
  | Backend_error of string

type outcome_class = Normal_class | Exception_class | Backend_error_class

type result = {
  matches : bool;
  mismatch_reason : string option;
  diff : Yojson.Safe.t;
  ignored_flags : string list;
  expected_outcome : outcome_class;
  actual_outcome : outcome_class;
  expected_exception : string option;
  actual_exception : string option;
}

let outcome_class_to_string = function
  | Normal_class -> "normal"
  | Exception_class -> "exception"
  | Backend_error_class -> "backend_error"

let outcome_class = function
  | Normal _ -> Normal_class
  | Exception _ -> Exception_class
  | Backend_error _ -> Backend_error_class

let expected_outcome row =
  match row.expected_exception_kind with
  | Some _ -> Exception_class
  | None -> Normal_class

let actual_exception = function
  | Exception detail -> Some detail
  | Normal _ | Backend_error _ -> None

let backend_error = function
  | Backend_error detail -> Some detail
  | Normal _ | Exception _ -> None

let supported_input_keys =
  State.input_keys |> List.to_seq |> String_set.of_seq

let supported_output_keys =
  State.output_keys |> List.to_seq |> String_set.of_seq

let unsupported_keys supported state =
  state
  |> State.keys
  |> List.filter (fun key -> not (String_set.mem key supported))
  |> List.sort String.compare

let validate_scalar_row row =
  match unsupported_keys supported_input_keys row.initial_state with
  | _ :: _ as keys ->
      Some
        (Format.sprintf "unsupported initial_state keys: %s"
           (String.concat ", " keys))
  | [] -> (
      match (expected_outcome row, row.expected_final_state) with
      | Exception_class, Some _ ->
          Some "exception rows must not have expected_final_state"
      | Exception_class, None -> None
      | Normal_class, None -> Some "normal rows must have expected_final_state"
      | Normal_class, Some state -> (
          match unsupported_keys supported_output_keys state with
          | [] -> None
          | keys ->
              Some
                (Format.sprintf "unsupported expected_final_state keys: %s"
                   (String.concat ", " keys)))
      | Backend_error_class, _ -> assert false)

let known_flag_names =
  State.flag_bits |> List.map fst |> List.to_seq |> String_set.of_seq

let ignored_flags ?(ignore_af = false) row =
  (if ignore_af then "AF" :: row.undefined_flags else row.undefined_flags)
  |> List.filter (fun flag -> String_set.mem flag known_flag_names)
  |> List.sort_uniq String.compare

let normalized_flags ignored value =
  List.fold_left
    (fun acc (name, bit) ->
      if List.mem name ignored || not (Z.testbit value bit) then acc
      else State.set_bit acc bit)
    Z.zero State.flag_bits

let flag_diff expected actual =
  State.flag_bits
  |> List.filter_map (fun (name, bit) ->
         let expected_bit = if Z.testbit expected bit then 1 else 0 in
         let actual_bit = if Z.testbit actual bit then 1 else 0 in
         if expected_bit = actual_bit then None
         else
           Some
             ( name,
               `Assoc
                 [ ("expected", `Int expected_bit); ("actual", `Int actual_bit) ]
             ))
  |> fun fields -> `Assoc fields

let state_diff expected actual ignored =
  expected
  |> State.bindings
  |> List.filter_map (fun (key, expected_value) ->
         match State.find_opt key actual with
         | None ->
             Some
               ( key,
                 `Assoc
                   [ ("expected", `String (State.hex expected_value));
                     ("actual", `Null) ] )
         | Some actual_value when String.equal key "flag" ->
             let expected_flags = normalized_flags ignored expected_value in
             let actual_flags = normalized_flags ignored actual_value in
             if Z.equal expected_flags actual_flags then None
             else Some (key, flag_diff expected_flags actual_flags)
         | Some actual_value ->
             let expected_value = State.z64 expected_value in
             let actual_value = State.z64 actual_value in
             if Z.equal expected_value actual_value then None
             else
               Some
                 ( key,
                   `Assoc
                     [ ("expected", `String (State.hex expected_value));
                       ("actual", `String (State.hex actual_value)) ] ))
  |> fun fields -> `Assoc fields

let make_result row actual ignored matches mismatch_reason diff =
  {
    matches;
    mismatch_reason;
    diff;
    ignored_flags = ignored;
    expected_outcome = expected_outcome row;
    actual_outcome = outcome_class actual;
    expected_exception = row.expected_exception_kind;
    actual_exception = actual_exception actual;
  }

let compare_execution ?(ignore_af = false) row actual =
  let ignored = ignored_flags ~ignore_af row in
  let expected_class = expected_outcome row in
  let actual_class = outcome_class actual in
  if expected_class <> actual_class then
    let fields =
      [ ("expected_outcome", `String (outcome_class_to_string expected_class));
        ("actual_outcome", `String (outcome_class_to_string actual_class)) ]
    in
    let fields =
      match backend_error actual with
      | None -> fields
      | Some error -> fields @ [ ("backend_error", `String error) ]
    in
    make_result row actual ignored false (Some "outcome_mismatch")
      (`Assoc fields)
  else
    match actual with
    | Backend_error error ->
        make_result row actual ignored false (Some "backend_error")
          (`Assoc [ ("backend_error", `String error) ])
    | Exception _ ->
        make_result row actual ignored true None (`Assoc [])
    | Normal actual_state -> (
        match row.expected_final_state with
        | None ->
            make_result row actual ignored false (Some "missing_expected_state")
              (`Assoc [ ("expected_final_state", `Null) ])
        | Some expected_state ->
            let diff = state_diff expected_state actual_state ignored in
            let matches = diff = `Assoc [] in
            make_result row actual ignored matches
              (if matches then None else Some "state_mismatch")
              diff)
