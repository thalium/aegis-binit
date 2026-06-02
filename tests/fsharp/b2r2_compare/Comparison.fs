namespace B2R2Compare

open System
open System.Collections.Generic
open System.Globalization
open System.IO
open System.Text
open System.Text.Json

type OutcomeClass =
  | Normal
  | Exception
  | BackendError

module OutcomeClass =
  let toString = function
    | Normal -> "normal"
    | Exception -> "exception"
    | BackendError -> "backend_error"

type ExecutionResult =
  { OutcomeClass: OutcomeClass
    FinalState: Map<string, uint64> option
    ExceptionDetail: string option
    BackendError: string option }

type ExpectationRow =
  { TestCaseId: int64
    InstructionId: int
    Instruction: string
    Opcode: string
    StateIndex: int
    InitialState: Map<string, uint64>
    ExpectedFinalState: Map<string, uint64> option
    ExpectedExceptionKind: string option
    UndefinedFlags: string list
    TotalStates: int
    SelectedStates: int
    SelectedStateIndex: int }

type ComparisonResult =
  { Matches: bool
    MismatchReason: string option
    DiffJson: string
    IgnoredFlags: string list
    ExpectedOutcome: OutcomeClass
    ActualOutcome: OutcomeClass }

type CliOptions =
  { Dsn: string
    SampleStatesPerCase: int option
    LimitStates: int option
    Output: string }

module ScalarState =
  let registerKeys =
    [ "rax"
      "rbx"
      "rcx"
      "rdx"
      "r8"
      "r9"
      "rbp"
      "rsp" ]

  let inputKeys = registerKeys @ [ "flag"; "mem0_value" ]
  let outputKeys = inputKeys

  let usesMem0 row =
    Map.containsKey "mem0_value" row.InitialState
    || (row.ExpectedFinalState |> Option.exists (Map.containsKey "mem0_value"))

module StateJson =
  let private statusFlagBits =
    [ "CF", 0
      "PF", 2
      "AF", 4
      "ZF", 6
      "SF", 7
      "OF", 11 ]

  let private readUInt64 (value: JsonElement) =
    match value.ValueKind with
    | JsonValueKind.Number ->
      match value.TryGetUInt64() with
      | true, number -> number
      | false, _ -> uint64 (value.GetInt64())
    | JsonValueKind.String ->
      let text = value.GetString()
      if isNull text then 0UL
      elif text.StartsWith("0x", StringComparison.OrdinalIgnoreCase) then
        UInt64.Parse(text[2..], NumberStyles.HexNumber, CultureInfo.InvariantCulture)
      else UInt64.Parse(text, CultureInfo.InvariantCulture)
    | _ -> invalidArg (nameof value) $"unsupported state value: {value}"

  let parseState (json: string) =
    if String.IsNullOrWhiteSpace json || json = "null" then Map.empty
    else
      use doc = JsonDocument.Parse json
      doc.RootElement.EnumerateObject()
      |> Seq.map (fun prop -> prop.Name, readUInt64 prop.Value)
      |> Map.ofSeq

  let serialize (value: obj) =
    JsonSerializer.Serialize value

  let private formatFlagBits value =
    let dict = SortedDictionary<string, int>()
    for name, bit in statusFlagBits do
      dict[name] <- if value &&& (1UL <<< bit) = 0UL then 0 else 1
    dict :> obj

  let stateForJson allowedKeys (state: Map<string, uint64> option) =
    match state with
    | None -> null
    | Some state ->
      let allowed = Set.ofList allowedKeys
      let dict = SortedDictionary<string, obj>()
      for KeyValue(key, value) in state do
        if Set.contains key allowed then
          dict[key] <-
            if key = "flag" then formatFlagBits value
            else sprintf "0x%x" value :> obj
      dict :> obj

module Comparison =
  let private statusFlagBits =
    [ "CF", 0
      "PF", 2
      "AF", 4
      "ZF", 6
      "SF", 7
      "OF", 11 ]

  let private supportedInputKeys = Set.ofList ScalarState.inputKeys
  let private supportedOutputKeys = Set.ofList ScalarState.outputKeys

  let private unsupportedKeys supported state =
    state
    |> Map.keys
    |> Seq.filter (fun key -> not (Set.contains key supported))
    |> Seq.sort
    |> Seq.toList

  let private expectedOutcome row =
    if row.ExpectedExceptionKind.IsSome then Exception else Normal

  let validateScalarRow row =
    let badInitial = unsupportedKeys supportedInputKeys row.InitialState
    if not badInitial.IsEmpty then
      let keys = String.Join(", ", badInitial)
      Some $"unsupported initial_state keys: {keys}"
    else
      match expectedOutcome row, row.ExpectedFinalState with
      | Exception, Some _ -> Some "exception rows must not have expected_final_state"
      | Exception, None -> None
      | Normal, None -> Some "normal rows must have expected_final_state"
      | Normal, Some finalState ->
        let badFinal = unsupportedKeys supportedOutputKeys finalState
        if badFinal.IsEmpty then None
        else
          let keys = String.Join(", ", badFinal)
          Some $"unsupported expected_final_state keys: {keys}"
      | BackendError, _ -> Some "unexpected backend_error expected outcome"

  let backendErrorResult reason =
    { OutcomeClass = BackendError
      FinalState = None
      ExceptionDetail = None
      BackendError = Some reason }

  let private normalizedFlags ignored value =
    statusFlagBits
    |> List.filter (fun (name, _) -> not (Set.contains name ignored))
    |> List.fold (fun mask (_, bit) -> mask ||| (1UL <<< bit)) 0UL
    |> (&&&) value

  let private flagDiff expected actual =
    let diff = SortedDictionary<string, obj>()
    for name, bit in statusFlagBits do
      let expectedBit = if expected &&& (1UL <<< bit) = 0UL then 0 else 1
      let actualBit = if actual &&& (1UL <<< bit) = 0UL then 0 else 1
      if expectedBit <> actualBit then
        let values = SortedDictionary<string, int>()
        values["expected"] <- expectedBit
        values["actual"] <- actualBit
        diff[name] <- values
    diff :> obj

  let private stateDiff expected actual ignoredFlags =
    let diff = SortedDictionary<string, obj>()
    for KeyValue(key, expectedValue) in expected do
      match Map.tryFind key actual with
      | None ->
        let values = SortedDictionary<string, obj>()
        values["expected"] <- sprintf "0x%x" expectedValue
        values["actual"] <- null
        diff[key] <- values
      | Some actualValue when key = "flag" ->
        let expectedFlags = normalizedFlags ignoredFlags expectedValue
        let actualFlags = normalizedFlags ignoredFlags actualValue
        if expectedFlags <> actualFlags then
          diff[key] <- flagDiff expectedFlags actualFlags
      | Some actualValue when expectedValue <> actualValue ->
        let values = SortedDictionary<string, string>()
        values["expected"] <- sprintf "0x%x" expectedValue
        values["actual"] <- sprintf "0x%x" actualValue
        diff[key] <- values
      | Some _ -> ()
    diff

  let compareExecution row actual =
    let ignoredFlags =
      row.UndefinedFlags
      |> List.filter (fun name -> statusFlagBits |> List.exists (fun (flag, _) -> flag = name))
      |> List.sort
    let expectedOutcome = expectedOutcome row
    let actualOutcome = actual.OutcomeClass

    let result matches reason diff =
      { Matches = matches
        MismatchReason = reason
        DiffJson = StateJson.serialize diff
        IgnoredFlags = ignoredFlags
        ExpectedOutcome = expectedOutcome
        ActualOutcome = actualOutcome }

    if expectedOutcome <> actualOutcome then
      let diff = SortedDictionary<string, obj>()
      diff["expected_outcome"] <- OutcomeClass.toString expectedOutcome
      diff["actual_outcome"] <- OutcomeClass.toString actualOutcome
      actual.BackendError |> Option.iter (fun error -> diff["backend_error"] <- error)
      result false (Some "outcome_mismatch") diff
    elif actualOutcome = BackendError then
      let diff = SortedDictionary<string, obj>()
      diff["backend_error"] <- actual.BackendError |> Option.defaultValue "unknown backend error"
      result false (Some "backend_error") diff
    elif expectedOutcome = Exception then
      result true None (SortedDictionary<string, obj>())
    else
      match row.ExpectedFinalState, actual.FinalState with
      | None, _ ->
        let diff = SortedDictionary<string, obj>()
        diff["expected_final_state"] <- null
        result false (Some "missing_expected_state") diff
      | _, None ->
        let diff = SortedDictionary<string, obj>()
        diff["actual_final_state"] <- null
        result false (Some "missing_actual_state") diff
      | Some expected, Some actualState ->
        let diff = stateDiff expected actualState (Set.ofList ignoredFlags)
        result (diff.Count = 0) (if diff.Count = 0 then None else Some "state_mismatch") diff

module MismatchCsv =
  let private fieldNames =
    [ "tool"
      "test_case_id"
      "state_index"
      "instruction"
      "opcode"
      "initial_state_json"
      "expected_outcome"
      "actual_outcome"
      "expected_exception"
      "actual_exception"
      "expected_state_json"
      "actual_state_json"
      "diff_json"
      "ignored_flags"
      "mismatch_reason" ]

  let private escape (value: string) =
    let value = if isNull value then "" else value
    if value.IndexOfAny [| '"'; ','; '\n'; '\r' |] >= 0 then
      "\"" + value.Replace("\"", "\"\"") + "\""
    else value

  let private writeRow (writer: StreamWriter) values =
    values
    |> List.map escape
    |> String.concat ","
    |> writer.WriteLine

  let openWriter (path: string) =
    let dir = Path.GetDirectoryName path
    if not (String.IsNullOrEmpty dir) then Directory.CreateDirectory dir |> ignore
    let writer = new StreamWriter(path, false, UTF8Encoding(false))
    writeRow writer fieldNames
    writer

  let writeMismatch (writer: StreamWriter) row actual comparison =
    [ "b2r2"
      string row.TestCaseId
      string row.StateIndex
      row.Instruction
      row.Opcode
      StateJson.stateForJson ScalarState.inputKeys (Some row.InitialState) |> StateJson.serialize
      OutcomeClass.toString comparison.ExpectedOutcome
      OutcomeClass.toString comparison.ActualOutcome
      row.ExpectedExceptionKind |> Option.defaultValue ""
      actual.ExceptionDetail |> Option.defaultValue ""
      StateJson.stateForJson ScalarState.outputKeys row.ExpectedFinalState |> StateJson.serialize
      StateJson.stateForJson ScalarState.outputKeys actual.FinalState |> StateJson.serialize
      comparison.DiffJson
      String.Join(",", comparison.IgnoredFlags)
      comparison.MismatchReason |> Option.defaultValue "" ]
    |> writeRow writer
