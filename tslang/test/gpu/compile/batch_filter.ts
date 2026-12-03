// gpuFilter inside gpuBatch: its arrays come back from the batch's GPU (__tslang_gpu_array_back) before it reads
// how many it kept and sizes its result on the CPU (test/gpu/gpu_batch_callbacks.ts runs it)
export function keepBig(a: number[]): number[] {
    let kept: number[] = [];
    gpuBatch(() => {
        kept = gpuFilter(a, (y) => y > 10);
    });
    return kept;
}
