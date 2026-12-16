// an f16[] is no NpuArray
function size(d: NpuArray) { return d.length; }
const a: f16[] = [];
print(size(a));
