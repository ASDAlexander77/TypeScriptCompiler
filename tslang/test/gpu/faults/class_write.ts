// a field of a class object written past the end of an array of them: said as the element's read, which comes
// first; the write goes to the GPU's own zeroed object
class P {
    x: number = 1;
}

@kernel
function k(i: int, ps: P[]) {
    ps[i].x = 2;
}

function main() {
    const ps: P[] = [new P(), new P(), new P()];
    print("before");
    gpuLaunch(k, 4, ps);
    print("after");
}
