# Kernel faults

Each program here has a kernel write or read past the end of an array, in one way or another, on the GPU. Such a
write is not made, such a read gives 0, and the program stops after the kernel with (on stderr, exit code 1):

    tslang gpu: the kernel 'k' wrote past the end of an array: element <index> of <length> (GPU thread <x>)
    tslang gpu: the kernel 'k' read past the end of an array: element <index> of <length> (GPU thread <x>)

`too_deep.ts` calls a function that calls itself (and makes objects) deeper than its copies on the GPU go:

    tslang gpu: the kernel 'k' called a function that calls itself more than 16 calls deep, as deep as its copies on the GPU go (GPU thread <x>)

`stack_full.ts` calls a function of numbers that calls itself deeper than its stack on the GPU goes (its
frames in 16 KB a thread; the depth is the function's own):

    tslang gpu: the kernel 'k' called a function that calls itself more than <depth> calls deep, as deep as its stack on the GPU goes (GPU thread <x>)

The `read*.ts` ones read; `add_assign.ts` (`a[i] += v`) is said as its read, which comes first, as is
`class_write.ts`'s field of a class object past the end of an array of them (the element's read).

Each prints `before` first, and never `after`. They need a GPU and its driver, so they are not part of the test
suite; run each under the JIT and as an executable:

    for f in tslang/test/gpu/faults/*.ts; do tslang --emit=jit $f; echo "exit $?"; done
