// -mm=own: a kernel changes the fields of numbers of the launch's objects (the copy back writes them), and makes
// arrays of its own (a helper array of a size known when compiled) - no error
class P {
    x: number;
    y: number;
    constructor(x: number, y: number) { this.x = x; this.y = y; }
}

@kernel
function step(i: int, ps: P[], by: number) {
    const tmp: number[] = [ps[i].x, ps[i].y];
    ps[i].x = tmp[0] + by;
    ps[i].y = tmp[1] * by;
}

function main() {
    const ps: P[] = [];
    for (let i = 0; i < 16; i++) ps.push(new P(i, i + 1));
    gpuLaunch(step, 16, ps, 2);
    print(ps[3].x, ps[3].y);
}
