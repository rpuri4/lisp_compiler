open Tensor_lisp

let read_source path_opt =
  match path_opt with
  | Some path -> In_channel.with_open_bin path In_channel.input_all
  | None -> In_channel.input_all stdin

let string_of_value value =
  match value.Tensor.Value.shape with
  | [] -> Printf.sprintf "%0.4f" value.Tensor.Value.data.(0)
  | dims ->
      let dims_s = dims |> List.map string_of_int |> String.concat "x" in
      Printf.sprintf "tensor[%s]" dims_s

let () =
  let source =
    if Array.length Sys.argv > 1 then read_source (Some Sys.argv.(1)) else read_source None
  in
  let program, result = Compiler.run source in
  print_endline "=== Optimized Bytecode ===";
  print_endline (Compiler.pp_program program);
  match result with
  | None -> ()
  | Some value -> Printf.printf "\nResult: %s\n" (string_of_value value)
