open Ast

module Sexpr = struct
  type t =
    | Atom of string
    | List of t list
end

type token =
  | LParen
  | RParen
  | Symbol of string

let is_delim = function
  | '(' | ')' | '\n' | '\t' | ' ' | '\r' -> true
  | _ -> false

let tokenize source =
  let buf = Buffer.create 16 in
  let flush acc =
    if Buffer.length buf = 0 then acc
    else
      let sym = Buffer.contents buf in
      Buffer.clear buf;
      Symbol sym :: acc
  in
  let rec loop idx acc =
    if idx >= String.length source then List.rev (flush acc)
    else
      match source.[idx] with
      | '(' ->
          let acc = flush acc in
          loop (idx + 1) (LParen :: acc)
      | ')' ->
          let acc = flush acc in
          loop (idx + 1) (RParen :: acc)
      | c when is_delim c ->
          let acc = flush acc in
          loop (idx + 1) acc
      | c ->
          Buffer.add_char buf c;
          loop (idx + 1) acc
  in
  loop 0 []

let parse_sexpr tokens =
  let tokens = Array.of_list tokens in
  let len = Array.length tokens in
  let rec parse_list idx acc =
    if idx >= len then failwith "unexpected EOF"
    else
      match tokens.(idx) with
      | RParen -> (Sexpr.List (List.rev acc), idx + 1)
      | _ ->
          let node, next_idx = parse idx in
          parse_list next_idx (node :: acc)
  and parse idx =
    if idx >= len then failwith "unexpected EOF"
    else
      match tokens.(idx) with
      | LParen -> parse_list (idx + 1) []
      | RParen -> failwith "unexpected )"
      | Symbol s -> (Sexpr.Atom s, idx + 1)
  in
  let rec many idx acc =
    if idx >= len then List.rev acc
    else
      let node, next_idx = parse idx in
      many next_idx (node :: acc)
  in
  many 0 []

let float_of_atom_opt s =
  try Some (float_of_string s) with Failure _ -> None

let rec expr_of_sexpr sexpr =
  match sexpr with
  | Sexpr.Atom s -> (
      match float_of_atom_opt s with
      | Some value -> Literal (LFloat value)
      | None -> Symbol s)
  | Sexpr.List (Sexpr.Atom "tensor" :: Sexpr.Atom dtype :: Sexpr.List dims :: values) ->
      let dtype =
        match String.lowercase_ascii dtype with
        | "f32" -> Float32
        | "f64" -> Float64
        | other -> failwith (Printf.sprintf "unsupported dtype: %s" other)
      in
      let dims =
        dims
        |> List.map (function
             | Sexpr.Atom n -> int_of_string n
             | _ -> failwith "tensor dims must be integers")
      in
      let flat_values =
        values
        |> List.map expr_of_sexpr
        |> List.map (function
             | Literal (LFloat f) -> f
             | _ -> failwith "tensor values must be literals")
        |> Array.of_list
      in
      Literal (LTensor { dtype; shape = dims; values = flat_values })
  | Sexpr.List (Sexpr.Atom "let" :: Sexpr.List bindings :: body) -> (
      match bindings with
      | [Sexpr.List [Sexpr.Atom name; value]] ->
          Let (name, expr_of_sexpr value, seq_of_body body)
      | _ -> failwith "invalid let binding")
  | Sexpr.List (Sexpr.Atom "lambda" :: Sexpr.List params :: body) ->
      let params =
        params
        |> List.map (function
             | Sexpr.Atom name -> name
             | _ -> failwith "lambda params must be symbols")
      in
      Lambda (params, seq_of_body body)
  | Sexpr.List (Sexpr.Atom "if" :: cond :: yes :: no :: []) ->
      If (expr_of_sexpr cond, expr_of_sexpr yes, expr_of_sexpr no)
  | Sexpr.List (Sexpr.Atom name :: args) ->
      Call (name, List.map expr_of_sexpr args)
  | _ -> failwith "unsupported form"

and seq_of_body = function
  | [] -> Literal (LFloat 0.)
  | [single] -> expr_of_sexpr single
  | many -> Call ("begin", List.map expr_of_sexpr many)

let parse_program source : Ast.program =
  source |> tokenize |> parse_sexpr |> List.map expr_of_sexpr
