// gpuMin takes the least of 32- and 64-bit numbers
@kernel
function k(i: int, a: byte[]): byte {
    return a[i];
}

function main() {
    const a: byte[] = [1, 2];
    print(gpuMin(k, 2, a));
}
