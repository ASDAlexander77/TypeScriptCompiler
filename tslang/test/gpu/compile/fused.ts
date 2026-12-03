// a chain of maps written as one expression is one kernel: one launch, no arrays between (test/gpu/CMakeLists.txt)
function half(x: number): number {
    return x * 0.5;
}

export function chain(a: number[], k: number): number[] {
    return gpuMap(gpuMap(gpuMap(a, (x) => x * k), half), (y, i) => y + i);
}
