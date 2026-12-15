// -mm=own under the JIT (#1477): a program importing no .ts module is the whole program, as an executable built from
// source is, so a kernel's virtual call (w.bodies[i].step) reaches only the program's own methods (Body's, Heavy's),
// and a batch's launches (one exchanging two bodies) are not taken as maybe releasing what the closure borrows. The
// launches are behind a flag that stays false: the check is the compile's, which runs without a GPU
class Body {
    x: number = 0;
    v: number = 1;

    constructor(x: number, v: number) {
        this.x = x;
        this.v = v;
    }

    step(dt: number) {
        this.x = this.x + this.v * dt;
    }
}

class Heavy extends Body {
    mass: number = 10;

    step(dt: number) {
        this.x = this.x + (this.v * dt) / this.mass;
    }
}

class World {
    dt: number = 0.5;
    bodies: Body[] = [];
}

@kernel
function move(i: int, w: World) {
    w.bodies[i].step(w.dt);
}

@kernel
function swapPairs(i: int, w: World) {
    [w.bodies[2 * i], w.bodies[2 * i + 1]] = [w.bodies[2 * i + 1], w.bodies[2 * i]];
}

let launch = false;

function main() {
    let wrong = 0;
    const check = (ok: boolean) => {
        if (!ok) {
            wrong++;
        }
    };

    const n = 4;
    const bw = new World();
    bw.dt = 1;
    for (let i = 0; i < n; i++) {
        bw.bodies.push(i == 0 ? new Heavy(0, 1) : new Body(0, 1));
    }
    if (launch) {
        gpuBatch(() => {
            for (let s = 0; s < 10; s++) {
                gpuLaunch(move, n, bw);
            }
            gpuLaunch(swapPairs, n / 2, bw);
        });
    }
    check(bw.bodies[0].x == 0 && bw.bodies[n - 1].x == 0 && bw.bodies.length == n);
    print(wrong == 0 ? "own jit virtual: ok" : "own jit virtual: wrong");
}
