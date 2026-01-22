open Bytecode
module V = Tensor.Value
module Pool = Arena.Pool
module Handle = Arena.Handle

module Store = struct
  type t = {
    pool : Pool.t;
    table : (reg, V.t Handle.t) Hashtbl.t;
  }

  let create () = { pool = Pool.create (); table = Hashtbl.create 64 }

  let get store reg =
    match Hashtbl.find_opt store.table reg with
    | None -> failwith (Printf.sprintf "missing register %d" reg)
    | Some handle -> Option.get (Pool.get store.pool handle)

  let set store reg value =
    let handle = Pool.alloc store.pool value in
    Hashtbl.replace store.table reg handle
end

let value_of_literal = Tensor.Value.of_literal

let rec eval_instr store instr =
  let open Tensor in
  match instr.op with
  | Const lit -> Store.set store instr.id (value_of_literal lit)
  | Param _ -> ()
  | Add (lhs, rhs) -> Store.set store instr.id (add (Store.get store lhs) (Store.get store rhs))
  | BroadcastAdd (lhs, rhs) -> Store.set store instr.id (add (Store.get store lhs) (Store.get store rhs))
  | FusedAdd (lhs, rhs) -> Store.set store instr.id (add (Store.get store lhs) (Store.get store rhs))
  | Mul (lhs, rhs) -> Store.set store instr.id (mul (Store.get store lhs) (Store.get store rhs))
  | MatMul (lhs, rhs) -> Store.set store instr.id (matmul (Store.get store lhs) (Store.get store rhs))
  | Sum arg -> Store.set store instr.id (sum (Store.get store arg))
  | Grad (lambda, arg_reg) ->
      let grad = eval_grad store lambda (Store.get store arg_reg) in
      Store.set store instr.id grad

and eval_grad outer_store lambda input =
  match lambda.param_regs with
  | [ reg ] ->
      let node_map = Hashtbl.create 64 in
      let value_map = Hashtbl.create 64 in
      let input_node = Autodiff.input input in
      Hashtbl.add node_map reg input_node;
      Hashtbl.add value_map reg input;
      (* Helper to get value - check local map first, then outer store for captured vars *)
      let get_value r =
        match Hashtbl.find_opt value_map r with
        | Some v -> v
        | None -> Store.get outer_store r
      in
      let get_node r =
        match Hashtbl.find_opt node_map r with
        | Some n -> n
        | None ->
            (* Captured variable - create a constant input node *)
            let v = Store.get outer_store r in
            let n = Autodiff.input v in
            Hashtbl.replace value_map r v;
            Hashtbl.replace node_map r n;
            n
      in
      List.iter
        (fun instr ->
          if instr.id = reg then ()
          else
            let make_tensor f lhs rhs = f (get_value lhs) (get_value rhs) in
            let make_node f lhs rhs = f (get_node lhs) (get_node rhs) in
            match instr.op with
            | Param _ -> ()
            | Const lit ->
                let value = value_of_literal lit in
                let node = Autodiff.input value in
                Hashtbl.replace value_map instr.id value;
                Hashtbl.replace node_map instr.id node
            | Add (lhs, rhs) ->
                let value = make_tensor Tensor.add lhs rhs in
                let node = make_node Autodiff.add lhs rhs in
                Hashtbl.replace value_map instr.id value;
                Hashtbl.replace node_map instr.id node
            | BroadcastAdd (lhs, rhs) | FusedAdd (lhs, rhs) ->
                let value = make_tensor Tensor.add lhs rhs in
                let node = make_node Autodiff.add lhs rhs in
                Hashtbl.replace value_map instr.id value;
                Hashtbl.replace node_map instr.id node
            | Mul (lhs, rhs) ->
                let value = make_tensor Tensor.mul lhs rhs in
                let node = make_node Autodiff.mul lhs rhs in
                Hashtbl.replace value_map instr.id value;
                Hashtbl.replace node_map instr.id node
            | MatMul (lhs, rhs) ->
                let value = make_tensor Tensor.matmul lhs rhs in
                let node = make_node Autodiff.matmul lhs rhs in
                Hashtbl.replace value_map instr.id value;
                Hashtbl.replace node_map instr.id node
            | Sum arg ->
                let value = Tensor.sum (get_value arg) in
                let node = Autodiff.sum (get_node arg) in
                Hashtbl.replace value_map instr.id value;
                Hashtbl.replace node_map instr.id node
            | Grad _ -> failwith "nested grad unsupported")
        lambda.body;
      let output = Hashtbl.find node_map lambda.result in
      Autodiff.backward output;
      (match Autodiff.grad input_node with Some value -> value | None -> Tensor.ones_like input)
  | _ -> failwith "grad currently supports a single parameter"

let run program =
  Arena.configure_gc ~minor_heap_size:(4 * 1024 * 1024) ~space_overhead:50;
  let store = Store.create () in
  List.iter (fun instr -> eval_instr store instr) program.instructions;
  match program.result with
  | None -> None
  | Some reg -> Some (Store.get store reg)
