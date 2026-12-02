// a typed array's view read past its end, inside the buffer: the view's length is the one checked
@kernel
function k(i: int, a: Float32Array, out: Float32Array) {
    out[i] = a[i + 1];
}

function main() {
    const big = new Float32Array(10);
    const out = new Float32Array(5);
    print("before");
    gpuLaunch(k, 5, big.subarray(0, 5), out);
    print("after");
}
