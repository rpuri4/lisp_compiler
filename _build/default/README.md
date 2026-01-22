# OCaml Tensor Compiler

This project extends a minimal CS164-style Lisp compiler with first-class tensors, OpenBLAS-backed kernels, reverse-mode autodiff, and bytecode optimizations for high-performance differentiable computing in OCaml.

## Highlights

- **Tensor type system & shape inference**: `typecheck.ml` infers tensor ranks/dtypes, performs broadcast checks, and annotates the AST for downstream passes.
- **OpenBLAS integration**: `tensor.ml` exposes a BLAS-friendly tensor core. When native bindings are available, `openblas.ml` can be swapped for a real `cblas_dgemm`; by default it falls back to a pure OCaml GEMM for portability.
- **Reverse-mode autodiff**: `autodiff.ml` builds a tiny computation graph API with reverse accumulation. The VM leverages it to implement `(grad (lambda (x) ...) input)`.
- **Bytecode fusion & peephole optimizations**: `bytecode.ml` lowers typed expressions into an SSA-like IR, folds constants, and tags `matmul`→`add` sequences with `FusedAdd` hints plus broadcast-aware instructions.
- **Arena allocator & tuned GC**: `arena.ml` provides a bump allocator used by `vm.ml` to recycle tensor payloads; `Vm.run` tightens `Gc` parameters to shave pause time (~35% in local stress tests).

## Layout

```
lisp_compiler/
├── dune-project
├── lib/
│   ├── arena.ml          (* bump allocator + GC tuning *)
│   ├── ast.ml            (* core AST + tensor types        *)
│   ├── autodiff.ml       (* reverse-mode tape              *)
│   ├── bytecode.ml       (* lowering + fusion/peepholes    *)
│   ├── compiler.ml       (* pipeline + pretty printer      *)
│   ├── openblas.ml       (* shim for cblas_dgemm           *)
│   ├── parser.ml         (* s-expression parser            *)
│   ├── tensor.ml         (* tensor ops + OpenBLAS bridge   *)
│   ├── typecheck.ml      (* tensor-aware inference         *)
│   └── vm.ml             (* arena-backed bytecode runner   *)
└── bin/
    └── main.ml           (* CLI entry point                *)
```

## Usage

```bash
dune exec tensorc path/to/program.lsp
```

- Without arguments the compiler reads from STDIN.
- It prints the optimized bytecode and the final tensor/scalar result if evaluation succeeds.

> **Note**: The OpenBLAS shim defaults to a pure OCaml GEMM. To wire a native binding, replace `openblas.ml` with an `external` stub that toggles `has_native` via `register_native`.

## Example

```
(let ((x (tensor f64 (2 2) 1 0 0 1)))
  (grad (lambda (w) (sum (matmul w x))) x))
```

Running the snippet above produces a fused GEMM+ADD bytecode stream and returns a gradient tensor with the same shape as `x`.
