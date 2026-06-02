open OUnit2

module Lib = Binsec_compare_lib

let state fields =
  List.fold_left
    (fun state (key, value) -> Lib.State.add key (Z.of_string value) state)
    Lib.State.empty fields

let row ?(initial_state = state [ ("rax", "1"); ("flag", "0") ])
    ?(expected_final_state = Some (state [ ("rax", "2"); ("flag", "0") ]))
    ?expected_exception_kind ?(undefined_flags = []) ?(instruction_id = 1)
    ?(test_case_id = 1L) ?(state_index = 0) ?(opcode = "48 89 d8")
    ?(instruction = "mov rax, rbx") () =
  {
    Lib.Comparison.test_case_id;
    instruction_id;
    instruction;
    opcode;
    state_index;
    initial_state;
    expected_final_state;
    expected_exception_kind;
    undefined_flags;
    total_states = 1;
    selected_states = 1;
    selected_state_index = 0;
  }

let assert_z expected actual =
  assert_equal ~printer:(Z.format "%#x") (Z.of_string expected) actual

let test_json_u64 _ =
  let parsed =
    Lib.State.of_json_string
      {|{"rax":18446744073709551615,"rbx":"0xffffffffffffffff"}|}
  in
  assert_z "0xffffffffffffffff"
    (Option.get (Lib.State.find_opt "rax" parsed));
  assert_z "0xffffffffffffffff"
    (Option.get (Lib.State.find_opt "rbx" parsed))

let test_undefined_flag_masking _ =
  let row =
    row ~expected_final_state:(Some (state [ ("flag", "0") ]))
      ~undefined_flags:[ "CF" ] ()
  in
  let actual = Lib.Comparison.Normal (state [ ("flag", "1") ]) in
  assert_bool "CF should be ignored"
    (Lib.Comparison.compare_execution row actual).matches

let test_ignore_af _ =
  let row = row ~expected_final_state:(Some (state [ ("flag", "0") ])) () in
  let actual = Lib.Comparison.Normal (state [ ("flag", "0x10") ]) in
  assert_bool "AF should be compared by default"
    (not (Lib.Comparison.compare_execution row actual).matches);
  let result = Lib.Comparison.compare_execution ~ignore_af:true row actual in
  assert_bool "AF should be ignored when requested" result.matches;
  assert_equal [ "AF" ] result.ignored_flags

let test_scalar_contract _ =
  let row = row ~initial_state:(state [ ("rsi", "1") ]) () in
  assert_equal
    (Some "unsupported initial_state keys: rsi")
    (Lib.Comparison.validate_scalar_row row)

let test_state_mismatch _ =
  let row =
    row ~expected_final_state:(Some (state [ ("rax", "2") ])) ()
  in
  let result =
    Lib.Comparison.compare_execution row
      (Lib.Comparison.Normal (state [ ("rax", "3") ]))
  in
  assert_equal (Some "state_mismatch") result.mismatch_reason

let test_skip_after_first_instruction_failure _ =
  let rows consume =
    consume (row ~instruction_id:1 ~test_case_id:1L ~state_index:0 ());
    consume (row ~instruction_id:1 ~test_case_id:2L ~state_index:0 ());
    consume (row ~instruction_id:2 ~test_case_id:3L ~state_index:0 ())
  in
  let executed = ref [] in
  let stats =
    Lib.Engine.process_rows ~total_rows:3
      ~write_mismatch:(fun _ _ _ -> ())
      ~execute:(fun row ->
        executed := row.Lib.Comparison.instruction_id :: !executed;
        if row.instruction_id = 1 then Lib.Comparison.Backend_error "boom"
        else Lib.Comparison.Normal (Option.get row.expected_final_state))
      rows
  in
  assert_equal [ 2; 1 ] !executed;
  assert_equal 2 stats.processed;
  assert_equal 1 stats.skipped_after_failure

let test_limit_stops_row_source _ =
  let produced = ref 0 in
  let rows consume =
    List.iter
      (fun instruction_id ->
        incr produced;
        consume (row ~instruction_id ()))
      [ 1; 2; 3 ]
  in
  let stats =
    Lib.Engine.process_rows ~limit_states:1 ~total_rows:3
      ~write_mismatch:(fun _ _ _ -> ())
      ~execute:(fun row -> Lib.Comparison.Normal (Option.get row.expected_final_state))
      rows
  in
  assert_equal 1 stats.processed;
  assert_equal 2 !produced

let test_engine_ignore_af _ =
  let stats =
    Lib.Engine.process_rows ~ignore_af:true ~total_rows:1
      ~write_mismatch:(fun _ _ _ -> assert_failure "unexpected mismatch")
      ~execute:(fun _ -> Lib.Comparison.Normal (state [ ("flag", "0x10") ]))
      (fun consume ->
        consume
          (row ~expected_final_state:(Some (state [ ("flag", "0") ])) ()))
  in
  assert_equal 1 stats.processed;
  assert_equal 0 stats.mismatches

let test_runner_mov _ =
  let row =
    row
      ~initial_state:(state [ ("rax", "1"); ("rbx", "2"); ("flag", "0") ])
      ()
  in
  match Lib.Binsec_runner.execute row with
  | Lib.Comparison.Normal output ->
      assert_z "2" (Option.get (Lib.State.find_opt "rax" output))
  | Lib.Comparison.Exception detail ->
      assert_failure ("unexpected exception: " ^ detail)
  | Lib.Comparison.Backend_error error -> assert_failure error

let test_runner_mem0_indirect_store _ =
  let row =
    row ~instruction:"mov qword ptr [rax], rbx" ~opcode:"48 89 18"
      ~initial_state:
        (state
           [ ("rax", "0x666666010100"); ("rbx", "0x1234");
             ("mem0_value", "0"); ("flag", "0") ])
      ~expected_final_state:
        (Some (state [ ("mem0_value", "0x1234"); ("flag", "0") ]))
      ()
  in
  match Lib.Binsec_runner.execute row with
  | Lib.Comparison.Normal output ->
      assert_z "0x1234" (Option.get (Lib.State.find_opt "mem0_value" output))
  | Lib.Comparison.Exception detail ->
      assert_failure ("unexpected exception: " ^ detail)
  | Lib.Comparison.Backend_error error -> assert_failure error

let test_runner_mem0_absolute_store _ =
  let row =
    row ~instruction:"mov qword ptr [0x666666010100], rbx"
      ~opcode:"48 89 1d 00 f1 9a ff"
      ~initial_state:(state [ ("rbx", "0x1234"); ("mem0_value", "0"); ("flag", "0") ])
      ~expected_final_state:
        (Some (state [ ("mem0_value", "0x1234"); ("flag", "0") ]))
      ()
  in
  match Lib.Binsec_runner.execute row with
  | Lib.Comparison.Normal output ->
      assert_z "0x1234" (Option.get (Lib.State.find_opt "mem0_value" output))
  | Lib.Comparison.Exception detail ->
      assert_failure ("unexpected exception: " ^ detail)
  | Lib.Comparison.Backend_error error -> assert_failure error

let test_runner_mem0_absolute_load _ =
  let row =
    row ~instruction:"mov rax, qword ptr [0x666666010100]"
      ~opcode:"48 8b 05 00 f1 9a ff"
      ~initial_state:(state [ ("rax", "0"); ("mem0_value", "0x1234"); ("flag", "0") ])
      ~expected_final_state:(Some (state [ ("rax", "0x1234"); ("flag", "0") ]))
      ()
  in
  match Lib.Binsec_runner.execute row with
  | Lib.Comparison.Normal output ->
      assert_z "0x1234" (Option.get (Lib.State.find_opt "rax" output))
  | Lib.Comparison.Exception detail ->
      assert_failure ("unexpected exception: " ^ detail)
  | Lib.Comparison.Backend_error error -> assert_failure error

let test_runner_division_fault _ =
  let row =
    row ~instruction:"div rcx" ~opcode:"48 f7 f1"
      ~initial_state:
        (state [ ("rax", "1"); ("rdx", "0"); ("rcx", "0"); ("flag", "0") ])
      ~expected_final_state:None ~expected_exception_kind:"Division Error" ()
  in
  match Lib.Binsec_runner.execute row with
  | Lib.Comparison.Exception ("assertion_failure" | "division_by_zero") -> ()
  | Lib.Comparison.Exception detail ->
      assert_failure ("unexpected exception detail: " ^ detail)
  | Lib.Comparison.Normal _ -> assert_failure "expected an exception"
  | Lib.Comparison.Backend_error error -> assert_failure error

let test_runner_unsupported _ =
  let row = row ~instruction:"ud2" ~opcode:"0f 0b" () in
  match Lib.Binsec_runner.execute row with
  | Lib.Comparison.Backend_error _ -> ()
  | Lib.Comparison.Normal _ -> assert_failure "expected a backend error"
  | Lib.Comparison.Exception detail ->
      assert_failure ("unexpected architectural exception: " ^ detail)

let tests =
  "binsec compare"
  >::: [ "JSON unsigned u64" >:: test_json_u64;
         "undefined flag masking" >:: test_undefined_flag_masking;
         "ignore AF" >:: test_ignore_af;
         "scalar contract" >:: test_scalar_contract;
         "state mismatch" >:: test_state_mismatch;
         "skip after first instruction failure"
         >:: test_skip_after_first_instruction_failure;
         "limit stops row source" >:: test_limit_stops_row_source;
         "engine ignore AF" >:: test_engine_ignore_af;
         "runner mov" >:: test_runner_mov;
         "runner mem0 indirect store" >:: test_runner_mem0_indirect_store;
         "runner mem0 absolute store" >:: test_runner_mem0_absolute_store;
         "runner mem0 absolute load" >:: test_runner_mem0_absolute_load;
         "runner division fault" >:: test_runner_division_fault;
         "runner unsupported opcode" >:: test_runner_unsupported ]

let () = run_test_tt_main tests
