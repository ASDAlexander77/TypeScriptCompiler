// A GpuArray's and an NpuArray's handle under -mm=rc and own is a block the runtime makes and the program counts: one
// reference, the caller's, where the compiler's code keeps the count (#2457: the GPU's was kept where a string's
// length is, and a new GpuArray was given back at its first release). No GPU needed.
declare function __tslang_gpu_array_counted_alloc(bytes: index): Ref<int>;
declare function __tslang_npu_array_counted_alloc(bytes: index): Ref<int>;

function countOf(block: Ref<int>): int { return LoadReference(block[-1]); }
function lengthOf(block: Ref<int>): int { return LoadReference(block[-2]); }

const gpu = __tslang_gpu_array_counted_alloc(16);
const npu = __tslang_npu_array_counted_alloc(16);
print("gpu", countOf(gpu), lengthOf(gpu), LoadReference(gpu));
print("npu", countOf(npu), lengthOf(npu), LoadReference(npu));
