namespace B2R2Compare

open System
open System.Collections.Generic
open System.Diagnostics

module Program =
  let private usage = """
Usage: dotnet run --project tests/fsharp/b2r2_compare -- [options]

Options:
  --dsn VALUE
  --sample-states-per-case VALUE
  --limit-states VALUE
  --output VALUE
  --help
"""

  let private parseArgs (argv: string[]) =
    let mutable dsn = Db.defaultDsn
    let mutable sampleStatesPerCase = None
    let mutable limitStates = None
    let mutable output = "candidates/b2r2_mismatches.csv"
    let mutable index = 0

    let requireValue option =
      if index + 1 >= argv.Length then invalidArg option $"missing value for {option}"
      index <- index + 1
      argv[index]

    let positiveInt option =
      let value = requireValue option |> Int32.Parse
      if value <= 0 then invalidArg option "must be greater than zero"
      value

    while index < argv.Length do
      match argv[index] with
      | "--help" | "-h" ->
        printf "%s" usage
        Environment.Exit 0
      | "--dsn" -> dsn <- requireValue "--dsn"
      | "--sample-states-per-case" -> sampleStatesPerCase <- positiveInt "--sample-states-per-case" |> Some
      | "--limit-states" -> limitStates <- positiveInt "--limit-states" |> Some
      | "--output" -> output <- requireValue "--output"
      | unknown -> invalidArg unknown $"unknown argument: {unknown}"
      index <- index + 1

    { Dsn = dsn
      SampleStatesPerCase = sampleStatesPerCase
      LimitStates = limitStates
      Output = output }

  type private Stats =
    { Processed: int
      Mismatches: int
      ExpectedExceptions: int
      BackendErrors: int
      SkippedAfterFailure: int }

  module private Stats =
    let empty =
      { Processed = 0
        Mismatches = 0
        ExpectedExceptions = 0
        BackendErrors = 0
        SkippedAfterFailure = 0 }

  let private exceptionMessage (ex: exn) =
    let rec collect messages (current: exn) =
      if isNull current then List.rev messages
      else collect (current.Message :: messages) current.InnerException

    collect [] ex |> String.concat ": "

  type private Progress(totalRows) =
    let interactive = not Console.IsErrorRedirected
    let mutable advanced = 0
    let mutable current = ""

    member _.Update(row: ExpectationRow) =
      let ioLeft = max (row.SelectedStates - row.SelectedStateIndex - 1) 0
      current <- $"[{advanced}/{totalRows}] {row.Instruction} io_left={ioLeft} sampled={row.SelectedStates}/{row.TotalStates}"
      if interactive then eprintf "\r%-120s" current

    member _.Advance() =
      advanced <- advanced + 1

    member _.Failure(row: ExpectationRow, reason) =
      if interactive then eprintf "\r%-120s\r" ""
      eprintfn
        "FAIL %s (test_case_id=%d, state_index=%d, reason=%s); skipping further rows for instruction_id=%d"
        row.Instruction
        row.TestCaseId
        row.StateIndex
        reason
        row.InstructionId

    member _.Close() =
      if interactive then eprintf "\r%-120s\r" ""

  let private processRows options totalRows rows writer =
    let failedInstructionIds = HashSet<int>()
    let progress = Progress totalRows
    let mutable stats = Stats.empty
    let mutable keepRunning = true
    use enumerator = (rows: seq<ExpectationRow>).GetEnumerator()

    while keepRunning && enumerator.MoveNext() do
      let row = enumerator.Current
      match options.LimitStates with
      | Some limit when stats.Processed >= limit -> keepRunning <- false
      | _ ->
        progress.Update row
        if failedInstructionIds.Contains row.InstructionId then
          stats <- { stats with SkippedAfterFailure = stats.SkippedAfterFailure + 1 }
        else
          stats <-
            { stats with
                Processed = stats.Processed + 1
                ExpectedExceptions =
                  stats.ExpectedExceptions + (if row.ExpectedExceptionKind.IsSome then 1 else 0) }
          let actual =
            match Comparison.validateScalarRow row with
            | Some error -> Comparison.backendErrorResult $"scalar contract violation: {error}"
            | None -> B2R2Runner.runCase row
          if actual.OutcomeClass = BackendError then
            stats <- { stats with BackendErrors = stats.BackendErrors + 1 }
          let comparison = Comparison.compareExecution row actual
          if not comparison.Matches then
            MismatchCsv.writeMismatch writer row actual comparison
            writer.Flush()
            stats <- { stats with Mismatches = stats.Mismatches + 1 }
            failedInstructionIds.Add row.InstructionId |> ignore
            progress.Failure(row, comparison.MismatchReason |> Option.defaultValue "unknown_mismatch")
        progress.Advance()
    progress.Close()
    stats

  [<EntryPoint>]
  let main argv =
    try
      let options = parseArgs argv
      let stopwatch = Stopwatch.StartNew()
      let totalRows = Db.countExpectationRows options
      use writer = MismatchCsv.openWriter options.Output
      let stats = processRows options totalRows (Db.iterExpectationRows options) writer
      printfn
        "processed=%d mismatches=%d expected_exceptions=%d backend_errors=%d skipped_after_failure=%d sampled_per_case=%s sample_seed=%s elapsed=%.2fs output=%s"
        stats.Processed
        stats.Mismatches
        stats.ExpectedExceptions
        stats.BackendErrors
        stats.SkippedAfterFailure
        (options.SampleStatesPerCase |> Option.map string |> Option.defaultValue "all")
        (if options.SampleStatesPerCase.IsSome then "0" else "n/a")
        stopwatch.Elapsed.TotalSeconds
        options.Output
      0
    with ex ->
      eprintfn "error: %s" (exceptionMessage ex)
      1
