open Ast

module Shape = struct
  type t = int list

  exception Mismatch of string

  let product dims = List.fold_left ( * ) 1 dims

  let to_string dims =
    match dims with
    | [] -> "1"
    | _ -> dims |> List.map string_of_int |> String.concat "x"

  let check_rank dims rank =
    if List.length dims <> rank then
      raise
        (Mismatch
           (Printf.sprintf "expected rank %d but got %d" rank (List.length dims)))

  let broadcast lhs rhs =
    let rec aux acc lhs rhs =
      match (lhs, rhs) with
      | [], [] -> List.rev acc
      | h :: t, [] | [], h :: t -> aux (h :: acc) t []
      | lh :: lt, rh :: rt ->
          if lh = rh || lh = 1 || rh = 1 then
            aux ((max lh rh) :: acc) lt rt
          else
            raise
              (Mismatch
                 (Printf.sprintf "cannot broadcast %s with %s" (to_string lhs)
                    (to_string rhs)))
    in
    aux [] (List.rev lhs) (List.rev rhs)

  let pad dims target =
    let padding = target - List.length dims in
    if padding <= 0 then dims
    else List.init padding (fun _ -> 1) @ dims

  let coord_of_index dims idx =
    let dims = Array.of_list dims in
    let len = Array.length dims in
    let coord = Array.make len 0 in
    let remainder = ref idx in
    for i = len - 1 downto 0 do
      let dim = dims.(i) in
      coord.(i) <- (!remainder) mod dim;
      remainder := !remainder / dim
    done;
    coord

  let index_for dims coord =
    let dims = Array.of_list dims in
    let len = Array.length dims in
    let stride = ref 1 in
    let index = ref 0 in
    for i = len - 1 downto 0 do
      let dim = dims.(i) in
      let coord_value = if dim = 1 then 0 else coord.(i) in
      index := !index + (coord_value * !stride);
      stride := !stride * dim
    done;
    !index
end

module Value = struct
  type t = {
    dtype : dtype;
    shape : Shape.t;
    data : float array;
  }

  let element_count shape = Shape.product shape

  let zeros dtype shape =
    { dtype; shape; data = Array.make (element_count shape) 0.0 }

  let scalar f = { dtype = Float64; shape = []; data = [| f |] }

  let of_literal = function
    | LFloat f -> scalar f
    | LTensor { dtype; shape; values } -> { dtype; shape; data = values }

  let copy v = { v with data = Array.copy v.data }
end

let ensure_same_dtype lhs rhs =
  if lhs.Value.dtype <> rhs.Value.dtype then
    failwith "dtype mismatch"

let binary_map lhs rhs ~op =
  ensure_same_dtype lhs rhs;
  let shape = Shape.broadcast lhs.Value.shape rhs.Value.shape in
  let rank = List.length shape in
  let lhs_shape = Shape.pad lhs.Value.shape rank in
  let rhs_shape = Shape.pad rhs.Value.shape rank in
  let result = Value.zeros lhs.Value.dtype shape in
  let total = Value.element_count result.Value.shape in
  for idx = 0 to total - 1 do
    let coord = Shape.coord_of_index shape idx in
    let li = Shape.index_for lhs_shape coord in
    let ri = Shape.index_for rhs_shape coord in
    result.Value.data.(idx) <- op lhs.Value.data.(li) rhs.Value.data.(ri)
  done;
  result

let add lhs rhs = binary_map lhs rhs ~op:( +. )

let mul lhs rhs = binary_map lhs rhs ~op:( *. )

let matmul lhs rhs =
  ensure_same_dtype lhs rhs;
  Shape.check_rank lhs.Value.shape 2;
  Shape.check_rank rhs.Value.shape 2;
  let m = List.nth lhs.Value.shape 0 in
  let k = List.nth lhs.Value.shape 1 in
  let k' = List.nth rhs.Value.shape 0 in
  let n = List.nth rhs.Value.shape 1 in
  if k <> k' then failwith "inner dimension mismatch";
  let result = Value.zeros lhs.Value.dtype [ m; n ] in
  Openblas.gemm ~m ~n ~k ~alpha:1. ~beta:0. ~a:lhs.Value.data ~b:rhs.Value.data
    ~c:result.Value.data;
  result

let ones_like value =
  let clone = Value.copy value in
  Array.fill clone.Value.data 0 (Array.length clone.Value.data) 1.0;
  clone

let transpose2 value =
  Shape.check_rank value.Value.shape 2;
  let rows = List.nth value.Value.shape 0 in
  let cols = List.nth value.Value.shape 1 in
  let result = Value.zeros value.Value.dtype [ cols; rows ] in
  for r = 0 to rows - 1 do
    for c = 0 to cols - 1 do
      result.Value.data.(c * rows + r) <- value.Value.data.(r * cols + c)
    done
  done;
  result

let sum value =
  let total = Array.fold_left ( +. ) 0. value.Value.data in
  Value.scalar total
