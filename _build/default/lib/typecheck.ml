open Ast

module StringMap = Map.Make (String)

module Annotated = struct
  type t = {
    node : node;
    ty : ty;
  }

  and node =
    | Literal of literal
    | Symbol of string
    | Let of string * t * t
    | Lambda of string list * t
    | Call of string * t list
    | If of t * t * t
end

open Annotated

let annot node ty = { node; ty }

let tensor ?(dtype = Float64) shape = Tensor { dtype; shape }

let fixed_dims dims = List.map (fun d -> Fixed d) dims

let join_dtype a b = match (a, b) with Float64, _ | _, Float64 -> Float64 | Float32, Float32 -> Float32

let broadcast_dims lhs rhs =
  let rec aux acc lhs rhs =
    match (lhs, rhs) with
    | [], [] -> List.rev acc
    | h :: t, [] | [], h :: t -> aux (h :: acc) t []
    | lh :: lt, rh :: rt ->
        let dim =
          match (lh, rh) with
          | Fixed a, Fixed b when a = b -> Fixed a
          | Fixed 1, other | other, Fixed 1 -> other
          | Symbolic a, Symbolic b when a = b -> Symbolic a
          | Symbolic _, (Fixed _ as other) | (Fixed _ as other), Symbolic _ -> other
          | Symbolic a, Symbolic b -> Symbolic (a ^ "_" ^ b)
          | _ -> failwith "shape mismatch"
        in
        aux (dim :: acc) lt rt
  in
  aux [] (List.rev lhs) (List.rev rhs)

let expect_rank shape rank ctx =
  if List.length shape <> rank then
    failwith (Printf.sprintf "%s expects rank %d" ctx rank)

let extract_fixed = function
  | Fixed k -> k
  | Symbolic sym -> failwith (Printf.sprintf "expected fixed dim, got %s" sym)

let rec infer env expr =
  match expr with
  | Ast.Literal lit -> infer_literal lit
  | Symbol name -> infer_symbol env name
  | Let (name, value, body) -> infer_let env name value body
  | Lambda (params, body) -> infer_lambda env params body
  | Call (name, args) -> infer_call env name args
  | If (cond, yes, no) -> infer_if env cond yes no

and infer_literal = function
  | LFloat _ as lit -> annot (Literal lit) Scalar
  | LTensor { dtype; shape; _ } as lit -> annot (Literal lit) (tensor ~dtype (fixed_dims shape))

and infer_symbol env name =
  match StringMap.find_opt name env with
  | Some ty -> annot (Symbol name) ty
  | None -> failwith (Printf.sprintf "unbound symbol %s" name)

and infer_let env name value body =
  let value = infer env value in
  let env = StringMap.add name value.ty env in
  let body = infer env body in
  annot (Let (name, value, body)) body.ty

and infer_lambda env params body =
  let env = List.fold_left (fun acc param -> StringMap.add param Scalar acc) env params in
  let body = infer env body in
  let fn_ty = Function { params = List.map (fun _ -> Scalar) params; ret = body.ty } in
  annot (Lambda (params, body)) fn_ty

and infer_if env cond yes no =
  let cond = infer env cond in
  require_scalar cond.ty "if condition";
  let yes = infer env yes in
  let no = infer env no in
  unify yes.ty no.ty;
  annot (If (cond, yes, no)) yes.ty

and infer_call env name args =
  match (name, args) with
  | "begin", exprs -> infer_begin env exprs
  | ("add" | "+"), [ lhs; rhs ] -> infer_elementwise env "add" lhs rhs
  | ("mul" | "*"), [ lhs; rhs ] -> infer_elementwise env "mul" lhs rhs
  | "matmul", [ lhs; rhs ] -> infer_matmul env lhs rhs
  | "sum", [ arg ] -> infer_sum env arg
  | "grad", [ fn; arg ] -> infer_grad env fn arg
  | _ ->
      let inferred = List.map (infer env) args in
      annot (Call (name, inferred)) Scalar

and infer_sum env arg =
  let arg = infer env arg in
  match arg.ty with
  | Tensor _ -> annot (Call ("sum", [ arg ])) Scalar
  | _ -> failwith "sum expects a tensor"

and infer_begin env exprs =
  let typed = List.map (infer env) exprs in
  let ty = match List.rev typed with [] -> Unit | last :: _ -> last.ty in
  annot (Call ("begin", typed)) ty

and infer_elementwise env op lhs rhs =
  let lhs = infer env lhs in
  let rhs = infer env rhs in
  let ty =
    match (lhs.ty, rhs.ty) with
    | Tensor { dtype = dl; shape = sl }, Tensor { dtype = dr; shape = sr } ->
        let shape = broadcast_dims sl sr in
        tensor ~dtype:(join_dtype dl dr) shape
    | _ -> failwith (op ^ " expects tensors")
  in
  annot (Call (op, [ lhs; rhs ])) ty

and infer_matmul env lhs rhs =
  let lhs = infer env lhs in
  let rhs = infer env rhs in
  let result_ty =
    match (lhs.ty, rhs.ty) with
    | Tensor { dtype = dl; shape = [ a_m; a_k ] }, Tensor { dtype = dr; shape = [ b_k; b_n ] } ->
        let a_k = extract_fixed a_k in
        let b_k = extract_fixed b_k in
        if a_k <> b_k then failwith "matmul inner-dim mismatch";
        let result_shape = [ a_m; b_n ] in
        tensor ~dtype:(join_dtype dl dr) result_shape
    | _ -> failwith "matmul expects rank-2 tensors"
  in
  annot (Call ("matmul", [ lhs; rhs ])) result_ty

and infer_grad env fn_expr arg_expr =
  let arg = infer env arg_expr in
  (* Re-infer lambda with the correct parameter type from arg *)
  let fn = match fn_expr with
    | Ast.Lambda ([param], body) ->
        let env' = StringMap.add param arg.ty env in
        let body' = infer env' body in
        let fn_ty = Function { params = [arg.ty]; ret = body'.ty } in
        annot (Lambda ([param], body')) fn_ty
    | _ -> failwith "grad expects (lambda (x) body)"
  in
  let ty =
    match fn.ty with
    | Function { params = [ param_ty ]; ret = Scalar } when param_ty = arg.ty -> arg.ty
    | Function { params = _; ret } -> failwith (Printf.sprintf "grad lambda must return scalar, got %s" (match ret with Scalar -> "scalar" | Tensor _ -> "tensor" | _ -> "other"))
    | _ -> failwith "grad expects (lambda (x) ..) returning scalar"
  in
  annot (Call ("grad", [ fn; arg ])) ty

and require_scalar ty ctx =
  match ty with Scalar -> () | _ -> failwith (ctx ^ " must be scalar")

and unify lhs rhs =
  match (lhs, rhs) with
  | Scalar, Scalar -> ()
  | Tensor _, Tensor _ -> ()
  | Unit, Unit -> ()
  | _ -> failwith "type mismatch"

let infer_program prog = List.map (infer StringMap.empty) prog
