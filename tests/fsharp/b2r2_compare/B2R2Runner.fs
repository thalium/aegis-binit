namespace B2R2Compare

open System
open B2R2
open B2R2.BinIR
open B2R2.BinIR.LowUIR
open B2R2.FrontEnd
open B2R2.FrontEnd.BinLifter
open B2R2.MiddleEnd.ConcEval

module B2R2Runner =
  let private entryPageAddr = 0x666666660000UL
  let private pageSize = 0x1000UL
  let private mem0Addr = 0x666666010100UL
  let private isa = ISA "amd64"

  let private registers =
    ScalarState.registerKeys
    |> List.map (fun name -> name, name.ToUpperInvariant())

  let private statusFlags =
    [ "CF", 0
      "PF", 2
      "AF", 4
      "ZF", 6
      "SF", 7
      "OF", 11 ]

  let private setReg (regFactory: IRegisterFactory) (state: EvalState) (name: string) (value: uint64) =
    let registerId = regFactory.GetRegisterID name
    let registerType = regFactory.GetRegType registerId
    state.SetReg(registerId, BitVector(value, registerType))

  let private getReg (regFactory: IRegisterFactory) (state: EvalState) (name: string) =
    regFactory.GetRegisterID name
    |> state.GetReg
    |> BitVector.ToUInt64

  let private seedFlags regFactory state flagValue =
    for name, bit in statusFlags do
      setReg regFactory state name (if flagValue &&& (1UL <<< bit) = 0UL then 0UL else 1UL)

  let private readFlags regFactory state =
    statusFlags
    |> List.fold (fun flags (name, bit) ->
      if getReg regFactory state name &&& 1UL = 0UL then flags
      else flags ||| (1UL <<< bit)) 0UL

  let private setMem0 (state: EvalState) (value: uint64) =
    state.Memory.Write(mem0Addr, BitVector(value, 64<rt>), Endian.Little)

  let private getMem0 (state: EvalState) =
    match state.Memory.Read(mem0Addr, Endian.Little, 64<rt>) with
    | Ok value -> BitVector.ToUInt64 value
    | Error error -> invalidOp $"failed to read mem0_value: {error}"

  let private initializeState (handle: BinHandle) instructionAddr row =
    let regFactory = handle.RegisterFactory
    let initialRegisters =
      regFactory.GetAllRegVars()
      |> Array.map (fun reg -> regFactory.GetRegisterID reg, BitVector(0UL, Expr.TypeOf reg))
    let state = EvalState()
    state.InitializeContext(instructionAddr, initialRegisters)
    state.PC <- instructionAddr
    setReg regFactory state "RIP" instructionAddr
    setReg regFactory state "RSP" 0x200000UL
    for key, registerName in registers do
      Map.tryFind key row.InitialState
      |> Option.iter (setReg regFactory state registerName)
    if ScalarState.usesMem0 row then
      Map.tryFind "mem0_value" row.InitialState
      |> Option.defaultValue 0UL
      |> setMem0 state
    Map.tryFind "flag" row.InitialState
    |> Option.defaultValue 0UL
    |> seedFlags regFactory state
    regFactory, state

  let private evalStmts (stmts: Stmt[]) (state: EvalState) =
    state.PrepareInstrEval stmts
    let mutable sideEffect = None
    state.SideEffectEventHandler <-
      SideEffectEventHandler(fun effect state ->
        sideEffect <- Some(SideEffect.ToString effect)
        state.IsInstrTerminated <- true)
    while state.StmtIdx < stmts.Length && not state.IsInstrTerminated do
      Evaluator.evalStmt state stmts[state.StmtIdx]
    sideEffect

  let private finalState regFactory state row =
    registers
    |> List.map (fun (key, registerName) -> key, getReg regFactory state registerName)
    |> Map.ofList
    |> Map.add "flag" (readFlags regFactory state)
    |> fun finalState ->
      if ScalarState.usesMem0 row then Map.add "mem0_value" (getMem0 state) finalState
      else finalState

  let runCase row =
    try
      let bytes = Convert.FromHexString(row.Opcode.Trim())
      let instructionAddr = entryPageAddr + pageSize - uint64 bytes.Length
      let handle = BinHandle(bytes, isa, Some instructionAddr, false)
      let lifter = handle.NewLiftingUnit()
      let instruction = lifter.ParseInstruction instructionAddr
      let stmts = lifter.LiftInstruction instruction
      let regFactory, state = initializeState handle instructionAddr row
      match evalStmts stmts state with
      | Some detail ->
        { OutcomeClass = OutcomeClass.Exception
          FinalState = None
          ExceptionDetail = Some detail
          BackendError = None }
      | None ->
        { OutcomeClass = Normal
          FinalState = finalState regFactory state row |> Some
          ExceptionDetail = None
          BackendError = None }
    with ex ->
      { OutcomeClass = BackendError
        FinalState = None
        ExceptionDetail = None
        BackendError = Some $"{ex.GetType().Name}: {ex.Message}" }
