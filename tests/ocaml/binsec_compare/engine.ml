module Int_set = Set.Make (Int)

exception Stop_processing

type stats = {
  processed : int;
  mismatches : int;
  expected_exceptions : int;
  backend_errors : int;
  skipped_after_failure : int;
}

let empty_stats =
  {
    processed = 0;
    mismatches = 0;
    expected_exceptions = 0;
    backend_errors = 0;
    skipped_after_failure = 0;
  }

type progress = {
  total_rows : int;
  mutable advanced : int;
  interactive : bool;
}

let make_progress total_rows =
  { total_rows; advanced = 0; interactive = Unix.isatty Unix.stderr }

let update_progress progress row =
  if progress.interactive then
    let io_left =
      max (row.Comparison.selected_states - row.selected_state_index - 1) 0
    in
    Format.eprintf "\r[%d/%d] %s io_left=%d sampled=%d/%d%!"
      progress.advanced progress.total_rows row.instruction io_left
      row.selected_states row.total_states

let advance progress = progress.advanced <- progress.advanced + 1

let close_progress progress =
  if progress.interactive then Format.eprintf "\r%120s\r%!" ""

let failure progress row reason =
  close_progress progress;
  Format.eprintf
    "FAIL %s (test_case_id=%Ld, state_index=%d, reason=%s); skipping further rows for instruction_id=%d\n%!"
    row.Comparison.instruction row.test_case_id row.state_index reason
    row.instruction_id

let process_rows ?limit_states ?(ignore_af = false) ~total_rows ~write_mismatch
    ~execute rows =
  let progress = make_progress total_rows in
  let stats = ref empty_stats in
  let failed_instruction_ids = ref Int_set.empty in
  Fun.protect
    ~finally:(fun () -> close_progress progress)
    (fun () ->
      try
        rows (fun row ->
            match limit_states with
            | Some limit when !stats.processed >= limit -> raise Stop_processing
            | _ ->
                update_progress progress row;
                if Int_set.mem row.Comparison.instruction_id !failed_instruction_ids
                then
                  stats :=
                    {
                      !stats with
                      skipped_after_failure =
                        !stats.skipped_after_failure + 1;
                    }
                else (
                  stats :=
                    {
                      !stats with
                      processed = !stats.processed + 1;
                      expected_exceptions =
                        !stats.expected_exceptions
                        +
                        if Option.is_some row.expected_exception_kind then 1
                        else 0;
                    };
                  let actual =
                    match Comparison.validate_scalar_row row with
                    | None -> execute row
                    | Some error ->
                        Comparison.Backend_error
                          ("scalar contract violation: " ^ error)
                  in
                  (match actual with
                  | Comparison.Backend_error _ ->
                      stats :=
                        { !stats with backend_errors = !stats.backend_errors + 1 }
                  | Comparison.Normal _ | Comparison.Exception _ -> ());
                  let comparison =
                    Comparison.compare_execution ~ignore_af row actual
                  in
                  if not comparison.matches then (
                    write_mismatch row actual comparison;
                    stats :=
                      { !stats with mismatches = !stats.mismatches + 1 };
                    failed_instruction_ids :=
                      Int_set.add row.instruction_id !failed_instruction_ids;
                    failure progress row
                      (Option.value comparison.mismatch_reason
                         ~default:"unknown_mismatch")));
                advance progress)
      with Stop_processing -> ());
  !stats
