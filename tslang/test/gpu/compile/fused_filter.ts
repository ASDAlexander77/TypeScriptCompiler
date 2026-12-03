// a chain with a filter is the filter's two kernels, the maps before it in the first and those after it in the
// second (test/gpu/CMakeLists.txt)
export function chain(a: number[], k: number): number[] {
    return gpuMap(gpuMap(gpuFilter(gpuMap(a, (x) => x * k), (y) => y > 0), (y, i) => y + i), (z) => z * 2);
}
