type dtype =
  | Float32
  | Float64

let string_of_dtype = function
  | Float32 -> "f32"
  | Float64 -> "f64"

type dim =
  | Fixed of int
  | Symbolic of string

let dim_to_string = function
  | Fixed k -> string_of_int k
  | Symbolic name -> name

type tensor_type = {
  dtype : dtype;
  shape : dim list;
}

type ty =
  | Scalar
  | Tensor of tensor_type
  | Function of { params : ty list; ret : ty }
  | Unit

let rec string_of_ty = function
  | Scalar -> "scalar"
  | Unit -> "unit"
  | Tensor { dtype; shape } ->
      let shape_s = shape |> List.map dim_to_string |> String.concat "x" in
      Printf.sprintf "tensor[%s,%s]" shape_s (string_of_dtype dtype)
  | Function { params; ret } ->
      let params_s = params |> List.map string_of_ty |> String.concat " -> " in
      Printf.sprintf "(%s -> %s)" params_s (string_of_ty ret)

type literal =
  | LFloat of float
  | LTensor of {
      dtype : dtype;
      shape : int list;
      values : float array;
    }

type expr =
  | Literal of literal
  | Symbol of string
  | Let of string * expr * expr
  | Lambda of string list * expr
  | Call of string * expr list
  | If of expr * expr * expr

and program = expr list

let rec map_expr f = function
  | Literal _ as lit -> f lit
  | Symbol _ as s -> f s
  | Let (name, value, body) -> f (Let (name, map_expr f value, map_expr f body))
  | Lambda (params, body) -> f (Lambda (params, map_expr f body))
  | If (c, t, e) -> f (If (map_expr f c, map_expr f t, map_expr f e))
  | Call (name, args) -> f (Call (name, List.map (map_expr f) args))
