// a typed array's view: past its end, not past the buffer's (the elements after the subarray are not touched)
@kernel
function k(i: int, a: Float32Array) {
    a[i + 1] = 7;
}

function main() {
    const big = new Float32Array(10);
    print("before");
    gpuLaunch(k, 5, big.subarray(0, 5));
    print("after");
}
