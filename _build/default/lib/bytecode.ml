open Ast
open Typecheck.Annotated

module IntMap = Map.Make (Int)

type reg = int

and lambda = {
  params : string list;
  param_regs : reg list;
  body : instr list;
  result : reg;
}

and op =
  | Const of literal
  | Param of string
  | Add of reg * reg
  | BroadcastAdd of reg * reg
  | FusedAdd of reg * reg
  | Mul of reg * reg
  | MatMul of reg * reg
  | Sum of reg
  | Grad of lambda * reg

and instr = {
  id : reg;
  op : op;
  ty : ty;
}

type program = {
  instructions : instr list;
  result : reg option;
}

let fresh =
  let c = ref 0 in
  fun () ->
    let id = !c in
    incr c;
    id

let make_instr op ty = { id = fresh (); op; ty }

module Env = Map.Make (String)

let rec compile_expr env acc (expr : t) =
  match expr.node with
  | Literal lit ->
      let node = make_instr (Const lit) expr.ty in
      (node.id, node :: acc)
  | Symbol name -> (Env.find name env, acc)
  | Let (name, value, body) ->
      let value_reg, acc = compile_expr env acc value in
      let env = Env.add name value_reg env in
      compile_expr env acc body
  | Call ("begin", exprs) -> compile_begin env acc exprs
  | Call ("add", [ lhs; rhs ]) | Call ("+", [ lhs; rhs ]) ->
      compile_elementwise env acc expr.ty lhs rhs `Add
  | Call ("mul", [ lhs; rhs ]) | Call ("*", [ lhs; rhs ]) ->
      compile_elementwise env acc expr.ty lhs rhs `Mul
  | Call ("matmul", [ lhs; rhs ]) ->
      let lhs_reg, acc = compile_expr env acc lhs in
      let rhs_reg, acc = compile_expr env acc rhs in
      let node = make_instr (MatMul (lhs_reg, rhs_reg)) expr.ty in
      (node.id, node :: acc)
  | Call ("sum", [ arg ]) ->
      let arg_reg, acc = compile_expr env acc arg in
      let node = make_instr (Sum arg_reg) expr.ty in
      (node.id, node :: acc)
  | Call ("grad", [ fn; arg ]) -> compile_grad env acc expr.ty fn arg
  | Lambda _ -> failwith "lambda must appear inside grad"
  | Call (name, _) -> failwith ("unsupported call: " ^ name)
  | If _ -> failwith "if lowering not implemented"

and compile_begin env acc = function
  | [] -> let zero = make_instr (Const (LFloat 0.)) Unit in (zero.id, zero :: acc)
  | [ expr ] -> compile_expr env acc expr
  | expr :: rest ->
      let _, acc = compile_expr env acc expr in
      compile_begin env acc rest

and compile_elementwise env acc ty lhs rhs op_kind =
  let lhs_reg, acc = compile_expr env acc lhs in
  let rhs_reg, acc = compile_expr env acc rhs in
  let op =
    match op_kind with
    | `Add ->
        let is_broadcast =
          match (lhs.ty, rhs.ty) with
          | Tensor { shape = s1; _ }, Tensor { shape = s2; _ } -> s1 <> s2
          | _ -> false
        in
        if is_broadcast then BroadcastAdd (lhs_reg, rhs_reg)
        else Add (lhs_reg, rhs_reg)
    | `Mul -> Mul (lhs_reg, rhs_reg)
  in
  let node = make_instr op ty in
  (node.id, node :: acc)

and compile_lambda outer_env (expr : t) : lambda =
  match expr.node with
  | Lambda (params, body) ->
      let env, acc, param_regs =
        List.fold_left
          (fun (env, acc, regs) param ->
            let node = make_instr (Param param) Scalar in
            (Env.add param node.id env, node :: acc, node.id :: regs))
          (outer_env, [], []) params
      in
      let result, acc = compile_expr env acc body in
      { params; param_regs = List.rev param_regs; body = List.rev acc; result }
  | _ -> failwith "grad expects lambda"

and compile_grad env acc ty fn arg =
  let lambda = compile_lambda env fn in
  let arg_reg, acc = compile_expr env acc arg in
  let node = make_instr (Grad (lambda, arg_reg)) ty in
  (node.id, node :: acc)

let compile_program (prog : t list) : program =
  let result, instrs =
    List.fold_left
      (fun (_result, acc) expr ->
        let reg, acc = compile_expr Env.empty acc expr in
        (Some reg, acc))
      (None, []) prog
  in
  { instructions = List.rev instrs; result }

let fold_binary op lhs rhs =
  match (lhs.op, rhs.op) with
  | Const l, Const r ->
      let open Tensor in
      let lv = Value.of_literal l in
      let rv = Value.of_literal r in
      let result =
        match op with
        | `Add -> add lv rv
        | `Mul -> mul lv rv
        | `BroadcastAdd -> add lv rv
      in
      let lit =
        if result.Value.shape = [] then LFloat result.Value.data.(0)
        else LTensor { dtype = result.Value.dtype; shape = result.Value.shape; values = result.Value.data }
      in
      Some (Const lit)
  | _ -> None

let peephole instructions =
  let table =
    List.fold_left (fun acc instr -> IntMap.add instr.id instr acc) IntMap.empty instructions
  in
  List.map
    (fun instr ->
      match instr.op with
      | Add (lhs, rhs) ->
          (match fold_binary `Add (IntMap.find lhs table) (IntMap.find rhs table) with
          | Some op -> { instr with op }
          | None -> instr)
      | Mul (lhs, rhs) ->
          (match fold_binary `Mul (IntMap.find lhs table) (IntMap.find rhs table) with
          | Some op -> { instr with op }
          | None -> instr)
      | BroadcastAdd (lhs, rhs) ->
          (match fold_binary `BroadcastAdd (IntMap.find lhs table) (IntMap.find rhs table) with
          | Some op -> { instr with op }
          | None -> instr)
      | _ -> instr)
    instructions

let fuse instructions =
  let table =
    List.fold_left (fun acc instr -> IntMap.add instr.id instr acc) IntMap.empty instructions
  in
  List.map
    (fun instr ->
      match instr.op with
      | Add (lhs, rhs) ->
          let is_matmul opt = match opt with
            | Some i -> (match i.op with MatMul _ -> true | _ -> false)
            | None -> false
          in
          if is_matmul (IntMap.find_opt lhs table) then
            { instr with op = FusedAdd (lhs, rhs) }
          else if is_matmul (IntMap.find_opt rhs table) then
            { instr with op = FusedAdd (lhs, rhs) }
          else instr
      | _ -> instr)
    instructions

let optimize program =
  let optimized = program.instructions |> peephole |> fuse in
  { program with instructions = optimized }
