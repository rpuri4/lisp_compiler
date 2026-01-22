let pipeline source =
  let ast = Parser.parse_program source in
  let typed = Typecheck.infer_program ast in
  let bytecode = Bytecode.compile_program typed in
  Bytecode.optimize bytecode

let run source =
  let program = pipeline source in
  (program, Vm.run program)

let pp_program program =
  let buf = Buffer.create 128 in
  List.iter
    (fun instr ->
      let line =
        match instr.Bytecode.op with
        | Const _ -> Printf.sprintf "%d CONST" instr.id
        | Param name -> Printf.sprintf "%d PARAM %s" instr.id name
        | Add (lhs, rhs) -> Printf.sprintf "%d ADD %d %d" instr.id lhs rhs
        | BroadcastAdd (lhs, rhs) ->
            Printf.sprintf "%d BCAST_ADD %d %d" instr.id lhs rhs
        | FusedAdd (lhs, rhs) -> Printf.sprintf "%d FUSED_ADD %d %d" instr.id lhs rhs
        | Mul (lhs, rhs) -> Printf.sprintf "%d MUL %d %d" instr.id lhs rhs
        | MatMul (lhs, rhs) -> Printf.sprintf "%d MATMUL %d %d" instr.id lhs rhs
        | Sum arg -> Printf.sprintf "%d SUM %d" instr.id arg
        | Grad _ -> Printf.sprintf "%d GRAD" instr.id
      in
      Buffer.add_string buf line;
      Buffer.add_char buf '\n')
    program.Bytecode.instructions;
  Buffer.contents buf
