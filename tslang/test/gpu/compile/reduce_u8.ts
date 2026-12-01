// a sum of bytes: refused
@kernel
function k(i: int, a: u16[]): u8 {
    return a[i];
}

function main() {
    const a: u16[] = [1];
    gpuReduce(k, 1, a);
}
