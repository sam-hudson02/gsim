"""gsim: rhombohedral multilayer graphene with Bernal stacking faults in an
in-plane magnetic field. Run `gsim --help` for the command line.

Every heavy calculation here diagonalises many small matrices (2N x 2N, N a
few tens), batched. Multithreaded BLAS only slows that down: splitting a
100 x 100 eigenproblem across 8 threads made it 4.5x slower than one
thread, and with several worker processes each spawning a full set of
threads the machine is oversubscribed many times over. So BLAS runs
single-threaded unless the environment already says otherwise; the
parallelism is across matrices and worker processes instead. This must
run before numpy is first imported, which is why it lives here.
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
