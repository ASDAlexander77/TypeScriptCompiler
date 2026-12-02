// an array of class objects holds the GPU's pointers to its copies, which do not come back: a kernel changes the
// objects' fields, not which objects the array holds
class P {
    x: number = 1;
}

@kernel
function k(i: int, ps: P[]) {
    if (i == 0) {
        ps[0] = ps[1];
    }
}

function main() {
    const ps: P[] = [new P(), new P()];
    gpuLaunch(k, 2, ps);
}
