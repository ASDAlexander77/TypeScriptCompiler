// an NpuArray is no array of the CPU's
function first(a: f16[]) { return a[0]; }
print(first(npuArray(4)));
