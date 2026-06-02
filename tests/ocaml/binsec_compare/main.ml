module Lib = Binsec_compare_lib

let default_dsn = "postgresql://x86db:x86db@localhost:5432/x86db"

type cli = {
  mutable dsn : string;
  mutable instruction_like : string option;
  mutable test_case_ids : int64 list;
  mutable sample_states_per_case : int option;
  mutable sample_seed : int;
  mutable limit_states : int option;
  mutable ignore_af : bool;
  mutable output : string;
}

let positive_int option value =
  match int_of_string_opt value with
  | Some value when value > 0 -> value
  | _ -> raise (Arg.Bad (option ^ " must be greater than zero"))

let int option value =
  match int_of_string_opt value with
  | Some value -> value
  | None -> raise (Arg.Bad (option ^ " must be an integer"))

let int64 option value =
  match Int64.of_string_opt value with
  | Some value -> value
  | None -> raise (Arg.Bad (option ^ " must be an integer"))

let parse_args () =
  let dsn =
    Sys.getenv_opt "X86DB_DSN" |> Option.value ~default:default_dsn
  in
  let cli =
    {
      dsn;
      instruction_like = None;
      test_case_ids = [];
      sample_states_per_case = None;
      sample_seed = 0;
      limit_states = None;
      ignore_af = false;
      output = "candidates/binsec_mismatches.csv";
    }
  in
  let options =
    [ ( "--dsn",
        Arg.String (fun value -> cli.dsn <- value),
        "VALUE PostgreSQL DSN (default: X86DB_DSN or local x86db)" );
      ( "--instruction-like",
        Arg.String (fun value -> cli.instruction_like <- Some value),
        "VALUE substring filter for instruction text and opcode" );
      ( "--test-case-id",
        Arg.String
          (fun value ->
            cli.test_case_ids <- int64 "--test-case-id" value :: cli.test_case_ids),
        "VALUE limit execution to a test case id; repeatable" );
      ( "--sample-states-per-case",
        Arg.String
          (fun value ->
            cli.sample_states_per_case <-
              Some (positive_int "--sample-states-per-case" value)),
        "VALUE deterministic pseudo-random state sample size per case" );
      ( "--sample-seed",
        Arg.String (fun value -> cli.sample_seed <- int "--sample-seed" value),
        "VALUE sample seed (default: 0)" );
      ( "--limit-states",
        Arg.String
          (fun value ->
            cli.limit_states <- Some (positive_int "--limit-states" value)),
        "VALUE stop after processing this many state rows" );
      ( "--ignore-af",
        Arg.Unit (fun () -> cli.ignore_af <- true),
        "Always ignore AF differences" );
      ( "--output",
        Arg.String (fun value -> cli.output <- value),
        "VALUE mismatch CSV path (default: candidates/binsec_mismatches.csv)" ) ]
  in
  Arg.parse options
    (fun value -> raise (Arg.Bad ("unexpected positional argument: " ^ value)))
    "binsec-compare [options]";
  { cli with test_case_ids = List.rev cli.test_case_ids }

let run () =
  let cli = parse_args () in
  let db_options =
    {
      Lib.Db.dsn = cli.dsn;
      instruction_like = cli.instruction_like;
      test_case_ids = cli.test_case_ids;
      sample_states_per_case = cli.sample_states_per_case;
      sample_seed = cli.sample_seed;
    }
  in
  let total_rows = Lib.Db.count_rows db_options in
  let channel = Lib.Csv_report.open_writer cli.output in
  let started_at = Unix.gettimeofday () in
  let stats =
    Fun.protect
      ~finally:(fun () -> close_out channel)
      (fun () ->
        Lib.Engine.process_rows ?limit_states:cli.limit_states
          ~ignore_af:cli.ignore_af ~total_rows
          ~write_mismatch:(fun row actual comparison ->
            Lib.Csv_report.write_mismatch channel row actual comparison;
            flush channel)
          ~execute:Lib.Binsec_runner.execute
          (fun consume -> Lib.Db.iter_rows db_options consume))
  in
  Printf.printf
    "processed=%d mismatches=%d expected_exceptions=%d backend_errors=%d skipped_after_failure=%d sampled_per_case=%s sample_seed=%s ignore_af=%b elapsed=%.2fs output=%s\n"
    stats.processed stats.mismatches stats.expected_exceptions
    stats.backend_errors stats.skipped_after_failure
    (Option.map string_of_int cli.sample_states_per_case
    |> Option.value ~default:"all")
    (if Option.is_some cli.sample_states_per_case then string_of_int cli.sample_seed
     else "n/a")
    cli.ignore_af
    (Unix.gettimeofday () -. started_at)
    cli.output

let error_message = function
  | Postgresql.Error error -> Postgresql.string_of_error error
  | exn -> Printexc.to_string exn

let () =
  try run ()
  with exn ->
    Format.eprintf "error: %s\n%!" (error_message exn);
    exit 1
