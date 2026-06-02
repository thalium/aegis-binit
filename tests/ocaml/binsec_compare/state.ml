module String_map = Map.Make (String)
module String_set = Set.Make (String)

type t = Z.t String_map.t

let scalar_register_keys =
  [ "rax"; "rbx"; "rcx"; "rdx"; "r8"; "r9"; "rbp"; "rsp" ]

let input_keys = scalar_register_keys @ [ "flag"; "mem0_value" ]
let output_keys = input_keys

let mem0_addr = Z.of_string "0x666666010100"
let fire_start_addr = Z.of_string "0x666666661000"
let mask64 = Z.(pred (shift_left one 64))
let z64 value = Z.logand value mask64
let set_bit value bit = Z.logor value (Z.shift_left Z.one bit)

let empty = String_map.empty
let add key value state = String_map.add key (z64 value) state
let find_opt = String_map.find_opt
let mem = String_map.mem
let bindings = String_map.bindings
let keys state = state |> String_map.to_seq |> Seq.map fst |> List.of_seq

let uses_mem0 initial expected =
  mem "mem0_value" initial
  ||
  match expected with
  | None -> false
  | Some state -> mem "mem0_value" state

let z_of_json = function
  | `Int value -> Z.of_int value
  | `Intlit value | `String value -> Z.of_string value
  | json ->
      invalid_arg
        (Format.asprintf "expected an integer state value, got %s"
           (Yojson.Safe.to_string json))

let of_json = function
  | `Assoc fields ->
      List.fold_left
        (fun state (key, value) -> add key (z_of_json value) state)
        empty fields
  | json ->
      invalid_arg
        (Format.asprintf "expected a JSON state object, got %s"
           (Yojson.Safe.to_string json))

let of_json_string value = Yojson.Safe.from_string value |> of_json

let hex value = Z.format "%#x" (z64 value)

let flag_bits =
  [ ("AF", 4); ("CF", 0); ("OF", 11); ("PF", 2); ("SF", 7); ("ZF", 6) ]

let flag_bits_json value =
  `Assoc
    (List.map
       (fun (name, bit) ->
         (name, `Int (if Z.testbit value bit then 1 else 0)))
       flag_bits)

let to_json ~allowed_keys state =
  let allowed = List.to_seq allowed_keys |> String_set.of_seq in
  state
  |> bindings
  |> List.filter_map (fun (key, value) ->
         if String_set.mem key allowed then
           Some
             ( key,
               if String.equal key "flag" then flag_bits_json value
               else `String (hex value) )
         else None)
  |> fun fields -> `Assoc fields

let option_to_json ~allowed_keys = function
  | None -> `Null
  | Some state -> to_json ~allowed_keys state
