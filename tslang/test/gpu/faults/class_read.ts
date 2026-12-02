// a field of a class object read past the end of an array of them: the element read past the end gives the GPU's
// own zeroed object, not a null to fault on
class P {
    x: number = 1;
}

@kernel
function k(i: int, ps: P[], out: number[]) {
    out[i] = ps[i + 1].x;
}

function main() {
    const ps: P[] = [new P(), new P(), new P()];
    const out: number[] = [0, 0, 0];
    print("before");
    gpuLaunch(k, 3, ps, out);
    print("after");
}
