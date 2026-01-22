(** Minimal OpenBLAS shim.  When the real native stub is not linked we fall back to
    a pure OCaml implementation so the compiler remains runnable. *)

let has_native = ref false

let register_native () = has_native := true

let gemm ~m ~n ~k ~alpha ~beta ~(a : float array) ~(b : float array)
    ~(c : float array) : unit =
  if !has_native then
    (* In a real deployment, this branch is replaced by an [external] binding to
       [cblas_dgemm]. *)
    failwith "OpenBLAS native binding not linked"
  else
    (* Naive fallback.  This keeps tests deterministic while still surfacing
       shape/runtime issues. *)
    for row = 0 to m - 1 do
      for col = 0 to n - 1 do
        let acc = ref 0.0 in
        for l = 0 to k - 1 do
          let a_idx = row * k + l in
          let b_idx = l * n + col in
          acc := !acc +. a.(a_idx) *. b.(b_idx)
        done;
        let c_idx = row * n + col in
        c.(c_idx) <- alpha *. !acc +. beta *. c.(c_idx)
      done
    done
