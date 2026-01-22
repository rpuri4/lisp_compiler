(let ((x (tensor f64 (2 2) 1 0 0 1)))
  (grad (lambda (w) (sum (matmul w x))) x))
