// a kernel is given an NpuArray as an f16[], and makes none
@kernel
function make(i: int, a: f16[]) {
    const d = npuArray(4);
    a[i] = d.length;
}
print(1);
