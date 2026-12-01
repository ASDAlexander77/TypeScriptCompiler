// Atomics on a u16[]: NVIDIA and AMD have them; Intel's SPIR-V does not everywhere, so for intel it is refused
@kernel
function k(i: int, a: u16[]) {
    Atomics.add(a, 0, 1);
}

function main() {
    const a: u16[] = [0];
    gpuLaunch(k, 4, a);
}
