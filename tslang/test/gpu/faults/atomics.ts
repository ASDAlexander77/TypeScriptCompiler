// an Atomics past the end
@kernel
function k(i: int, counts: int[]) {
    Atomics.add(counts, i, 1);
}

function main() {
    const counts: int[] = [0, 0, 0];
    print("before");
    gpuLaunch(k, 64, counts);
    print("after");
}
