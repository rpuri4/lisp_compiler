module T = Tensor
module V = Tensor.Value

module IntSet = Set.Make (Int)

type op =
  | Input
  | Add
  | Mul
  | MatMul
  | Sum

and node = {
  id : int;
  op : op;
  inputs : node list;
  value : V.t;
  mutable grad : V.t option;
}

let fresh =
  let c = ref 0 in
  fun () ->
    incr c;
    !c

let make ?(op = Input) ?(inputs = []) value =
  { id = fresh (); op; inputs; value; grad = None }

let input value = make value

let add lhs rhs = make ~op:Add ~inputs:[ lhs; rhs ] (T.add lhs.value rhs.value)

let mul lhs rhs = make ~op:Mul ~inputs:[ lhs; rhs ] (T.mul lhs.value rhs.value)

let matmul lhs rhs = make ~op:MatMul ~inputs:[ lhs; rhs ] (T.matmul lhs.value rhs.value)

let sum arg = make ~op:Sum ~inputs:[ arg ] (T.sum arg.value)

let rec topo acc visited node =
  if IntSet.mem node.id visited then (acc, visited)
  else
    let visited = IntSet.add node.id visited in
    let acc, visited =
      List.fold_left
        (fun (acc, visited) input ->
          let acc, visited = topo acc visited input in
          (acc, visited))
        (acc, visited) node.inputs
    in
    (node :: acc, visited)

let accumulate node incoming =
  node.grad <-
    Some
      (match node.grad with
      | None -> incoming
      | Some existing -> T.add existing incoming)

let propagate node =
  match (node.op, node.grad, node.inputs) with
  | _, None, _ -> ()
  | Input, Some _, _ -> ()
  | Add, Some g, inputs -> List.iter (fun n -> accumulate n g) inputs
  | Mul, Some g, [ lhs; rhs ] ->
      let dl = T.mul g rhs.value in
      let dr = T.mul g lhs.value in
      accumulate lhs dl;
      accumulate rhs dr
  | MatMul, Some g, [ lhs; rhs ] ->
      let rhs_t = T.transpose2 rhs.value in
      let lhs_t = T.transpose2 lhs.value in
      let dl = T.matmul g rhs_t in
      let dr = T.matmul lhs_t g in
      accumulate lhs dl;
      accumulate rhs dr
  | Sum, Some g, [ arg ] ->
      (* grad of sum is the scalar grad broadcast to input shape *)
      let grad_value = g.V.data.(0) in
      let expanded = T.ones_like arg.value in
      Array.iteri (fun i _ -> expanded.V.data.(i) <- grad_value) expanded.V.data;
      accumulate arg expanded
  | _ -> ()

let backward node =
  node.grad <- Some (T.ones_like node.value);
  let order, _ = topo [] IntSet.empty node in
  List.iter propagate order

let grad node = node.grad
