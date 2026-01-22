(lang dune 3.10)
(name tensor_lisp)
(generate_opam_files true)
(using menhir 2.1)

(package
 (name tensor_lisp)
 (synopsis "Lisp compiler with tensor support and autodiff")
 (depends ocaml dune))
