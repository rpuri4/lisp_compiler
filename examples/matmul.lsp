(let ((a (tensor f64 (2 3) 1 2 3 4 5 6)))
  (let ((b (tensor f64 (3 2) 1 0 0 1 1 0)))
    (matmul a b)))
