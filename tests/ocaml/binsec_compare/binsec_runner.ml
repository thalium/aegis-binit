open Binsec
open Binsec_sse
open Binsec_sse.Types
open Binsec_cli_disasm
open Binsec_sse_loader

module Query_metrics = Binsec_sse.Metrics.Query ()
module Path =
  Binsec_symbolic.Path.Make (Query_metrics) (Binsec_symbolic.Default.State)
module String_map = Map.Make (String)
module Var_set = Set.Make (Dba.Var)

type driver_outcome = Completed | Architectural_exception of string | Failed of string

type amd64_context = {
  defs_by_name : Dba.LValue.t String_map.t;
  zero_vars : Dba.Var.t list;
}

let amd64_context =
  lazy
    (Kernel_options.Machine.set Machine.amd64;
     let module Arch = (val Isa_helper.get Machine.amd64) in
     let defs =
       List.fold_left
         (fun map (name, lvalue) -> String_map.add name lvalue map)
         String_map.empty (Arch.get_defs ())
     in
     let zero_vars =
       String_map.fold
         (fun _ lvalue acc ->
           match lvalue with
           | Dba.LValue.Var var -> Var_set.add var acc
           | Dba.LValue.Restrict (var, _) -> Var_set.add var acc
           | Dba.LValue.Store _ -> acc)
         defs Var_set.empty
       |> Var_set.elements
     in
     { defs_by_name = defs; zero_vars })

let find_named_var defs name =
  match String_map.find_opt name defs with
  | Some (Dba.LValue.Var var) -> var
  | Some (Dba.LValue.Restrict (var, _)) -> var
  | Some (Dba.LValue.Store _) ->
      invalid_arg (Format.sprintf "expected %s to resolve to a variable" name)
  | None -> invalid_arg (Format.sprintf "missing amd64 definition for %s" name)

let zero_initialize_path path =
  let { zero_vars; _ } = Lazy.force amd64_context in
  List.iter
    (fun var ->
      Path.assign_v path var (Path.Value.constant (Bitvector.zeros var.size)))
    zero_vars

let assign_named_value path name value =
  let { defs_by_name; _ } = Lazy.force amd64_context in
  let var = find_named_var defs_by_name name in
  Path.assign_v path var
    (Path.Value.constant (Bitvector.create (State.z64 value) var.size))

let safe_eval_named path name =
  let { defs_by_name; _ } = Lazy.force amd64_context in
  let var = find_named_var defs_by_name name in
  Path.eval path (Dba.Expr.v var) |> Bitvector.value_of |> State.z64

let constant64 value =
  Dba.Expr.constant (Bitvector.create (State.z64 value) 64)

let seed_mem0 path value =
  Path.store path None ~addr:(constant64 State.mem0_addr) (constant64 value)
    Machine.LittleEndian

let read_mem0 path =
  Path.read path None ~addr:(constant64 State.mem0_addr) 8 Machine.LittleEndian
  |> Path.eval_v path |> Bitvector.value_of |> State.z64

(* Aegis places each opcode immediately before the fire page. *)
let instruction_addr opcode =
  Virtual_address.of_bigint
    Z.(sub State.fire_start_addr (of_int (Binstream.length opcode)))

let status_to_string = function
  | Halt -> "halt"
  | Cut -> "cut"
  | Merged -> "merged"
  | Stashed -> "stashed"
  | Unsatisfiable_assumption -> "unsatisfiable_assumption"
  | Assertion_failure -> "assertion_failure"
  | Max_depth -> "max_depth"
  | Enumeration_limit -> "enumeration_limit"
  | Unresolved_formula -> "unresolved_formula"
  | Non_executable_code -> "non_executable_code"
  | Error msg -> msg

module rec Driver : sig
  include
    Interpreter.DRIVER
      with type path = Path.t
       and type outcome = driver_outcome

  val dispatch : Path.t -> ([ `All ], Path.t) fiber -> outcome
  val resume : Path.t -> Path.t continuation -> outcome
end = struct
  type path = Path.t
  type outcome = driver_outcome

  let dispatch path fiber = Interpreter.dispatch path fiber (module Driver)

  let rec resume path = function
    | Continue succ -> dispatch path succ
    | Tail_call f -> resume path (f path)
    | Call (f, next) -> (
        match resume path (f path) with
        | Completed -> resume path next
        | Architectural_exception _ | Failed _ as outcome -> outcome)
    | Return -> Completed
    | Return_to succ -> dispatch path succ
    | Signal Halt -> Completed
    | Signal Assertion_failure -> Architectural_exception "assertion_failure"
    | Signal status -> Failed (status_to_string status)
    | Fork _ | Merge _ -> Failed "unexpected fork or merge request"

  let step : path -> ([ `Step ], path) fiber -> outcome =
   fun path (Step { addr; succ; _ }) ->
    Path.set_pc path addr;
    dispatch path succ

  let assign : path -> ([ `Assign ], path) fiber -> outcome =
   fun path (Assign { var; rval; succ }) ->
    Path.assign path var rval;
    dispatch path succ

  let clobber : path -> ([ `Clobber ], path) fiber -> outcome =
   fun path (Clobber { var; succ }) ->
    Path.clobber path var;
    dispatch path succ

  let load : path -> ([ `Load ], path) fiber -> outcome =
   fun path (Load { var; base; addr; dir; succ }) ->
    Path.load path var base ~addr dir;
    dispatch path succ

  let store : path -> ([ `Store ], path) fiber -> outcome =
   fun path (Store { base; addr; dir; rval; succ }) ->
    Path.store path base ~addr rval dir;
    dispatch path succ

  let symbolize : path -> ([ `Symbolize ], path) fiber -> outcome =
   fun path (Symbolize { var; succ }) ->
    Path.symbolize path var;
    dispatch path succ

  let apply : path -> ([ `Apply ], path) fiber -> outcome =
   fun path (Apply { f; succ }) ->
    f path;
    dispatch path succ

  let assume : path -> ([ `Assume ], path) fiber -> outcome =
   fun path (Assume { test; succ }) ->
    if Bitvector.is_zero (Path.eval path test) then
      Failed "unsatisfiable_assumption"
    else dispatch path succ

  let check : path -> ([ `Assert ], path) fiber -> outcome =
   fun path (Assert { test; succ }) ->
    if Bitvector.is_zero (Path.eval path test) then
      Architectural_exception "assertion_failure"
    else dispatch path succ

  let ite : path -> ([ `Branch ], path) fiber -> outcome =
   fun path (Branch { test; taken; fallthrough }) ->
    dispatch path
      (if Bitvector.is_zero (Path.eval path test) then fallthrough else taken)

  let goto : path -> ([ `Goto ], path) fiber -> outcome =
   fun _ (Goto _) -> Completed

  let jump : path -> ([ `Jump ], path) fiber -> outcome =
   fun path (Jump target) ->
    ignore (Path.eval path target);
    Completed

  let call : path -> ([ `Call ], path) fiber -> outcome =
   fun path (Call { f; succ }) -> resume path (Call (f, Continue succ))

  let tail_call : path -> ([ `Tail_call ], path) fiber -> outcome =
   fun path (Tail_call f) -> resume path (f path)
end

let entry_vertex graph =
  match
    Ir.Graph.fold_entries
      (fun vertex entry ->
        match entry with
        | None -> Some vertex
        | Some _ -> invalid_arg "expected a single graph entry vertex")
      graph None
  with
  | Some vertex -> vertex
  | None -> invalid_arg "instruction graph has no entry vertex"

let collect_state path uses_mem0 =
  let state =
    List.fold_left
      (fun state key -> State.add key (safe_eval_named path key) state)
      State.empty State.scalar_register_keys
  in
  let packed_flags =
    List.fold_left
      (fun packed (name, bit) ->
        let binsec_name = String.lowercase_ascii name in
        if Z.equal (safe_eval_named path binsec_name) Z.zero then packed
        else State.set_bit packed bit)
      Z.zero State.flag_bits
  in
  let state = State.add "flag" packed_flags state in
  if uses_mem0 then State.add "mem0_value" (read_mem0 path) state else state

let execute row =
  try
    Kernel_options.Machine.set Machine.amd64;
    let opcode = Binstream.of_nibbles row.Comparison.opcode in
    let instruction =
      Disasm_core.decode_binstream ~base:(instruction_addr opcode) opcode |> fst
    in
    let graph = Ir.Graph.of_instruction instruction in
    let config =
      Compiler.make_config ~echo:(fun _ _ -> ()) ~step:(fun _ _ _ -> ())
        (module Path) (module Compiler.Cse)
    in
    let compiler = Compiler.create config (graph :> Ir.View.t) in
    let fiber = Compiler.get compiler (entry_vertex graph) in
    let path = Path.create () in
    zero_initialize_path path;
    List.iter
      (fun key ->
        State.find_opt key row.initial_state
        |> Option.iter (assign_named_value path key))
      State.scalar_register_keys;
    State.find_opt "flag" row.initial_state
    |> Option.value ~default:Z.zero
    |> fun flag ->
    List.iter
      (fun (name, bit) ->
        assign_named_value path (String.lowercase_ascii name)
          (if Z.testbit flag bit then Z.one else Z.zero))
      State.flag_bits;
    let uses_mem0 =
      State.uses_mem0 row.initial_state row.expected_final_state
    in
    if uses_mem0 then
      State.find_opt "mem0_value" row.initial_state
      |> Option.value ~default:Z.zero |> seed_mem0 path;
    match Driver.dispatch path fiber with
    | Completed -> Comparison.Normal (collect_state path uses_mem0)
    | Architectural_exception detail -> Comparison.Exception detail
    | Failed reason -> Comparison.Backend_error reason
  with
  | Decoder.InstructionUnhandled msg ->
      Comparison.Backend_error ("instruction unhandled: " ^ msg)
  | Division_by_zero -> Comparison.Exception "division_by_zero"
  | Invalid_argument msg -> Comparison.Backend_error ("invalid argument: " ^ msg)
  | Failure msg -> Comparison.Backend_error ("failure: " ^ msg)
  | exn -> Comparison.Backend_error (Printexc.to_string exn)
