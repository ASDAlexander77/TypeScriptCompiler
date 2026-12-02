# Kernel faults

Each program here has a kernel write past the end of an array, in one way or another, on the GPU. That write is not
made, and the program stops after the kernel with (on stderr, exit code 1):

    tslang gpu: the kernel 'k' wrote past the end of an array: element <index> of <length> (GPU thread <x>)

Each prints `before` first, and never `after`. They need a GPU and its driver, so they are not part of the test
suite; run each under the JIT and as an executable:

    for f in tslang/test/gpu/faults/*.ts; do tslang --emit=jit $f; echo "exit $?"; done
