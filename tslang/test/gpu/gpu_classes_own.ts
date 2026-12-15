// gpu_classes.ts under -mm=own (docs/gpu.md's own section): the same kernels and checks, but no object is in two
// arrays at once (gc's program puts every even cell in `others` too, a second owner own cannot give it): `others`
// holds cells of its own.
//
// Class objects as kernel arguments (docs/gpu.md): one object, or an array of them. Each object goes to the GPU
// once however often the arguments name it, and its fields come back into the same object after the kernel; a
// kernel calls the methods no subclass overrides, and reads a base class's fields. A launch, gpuBatch and gpuReduce
// each take them. Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt
// compiles kernels on these).
//
//   tslang --emit=exe -mm=own gpu_classes_own.ts -o gpu_classes_own.exe

class Body {
    mass: number = 2;
}

class Particle extends Body {
    pos: [number, number] = [0, 0];
    v: number = 0;
    hits: int = 0;
    alive: boolean = true;

    constructor(x: number, v: number) {
        super();
        this.pos = [x, 0];
        this.v = v;
    }

    step(dt: number) {
        this.pos[0] = this.pos[0] + this.v * dt * this.mass;
        this.hits = this.hits + 1;
        this.alive = this.pos[0] < 100;
    }
}

class Settings {
    dt: number = 0.5;
    steps: int = 0;
}

@kernel
function move(i: int, ps: Particle[], s: Settings) {
    ps[i].step(s.dt);
    if (i == 0) {
        s.steps = s.steps + 1;
    }
}

class Cell {
    value: number = 0;
    count: int = 0;
}

@kernel
function fill(i: int, cells: Cell[], others: Cell[], s: Settings) {
    others[i].count = others[i].count + 1;
    cells[i].value = i * s.dt;
}

@kernel
function weigh(i: int, cells: Cell[], s: Settings): number {
    return cells[i].value * s.dt;
}

function main() {
    let bad = 0;

    const n = 1000;
    const ps: Particle[] = [];
    for (let i = 0; i < n; i++) {
        ps.push(new Particle(i, 1));
    }
    const s = new Settings();
    gpuLaunch(move, n, ps, s);
    for (let i = 0; i < n; i++) {
        // x + v * dt * mass = i + 1
        if (ps[i].pos[0] != i + 1 || ps[i].pos[1] != 0 || ps[i].hits != 1 || ps[i].alive != (i + 1 < 100)) {
            bad++;
        }
    }
    if (s.steps != 1) {
        bad++;
    }

    const cells: Cell[] = [];
    const others: Cell[] = [];
    for (let i = 0; i < n; i++) {
        cells.push(new Cell());
        others.push(new Cell());
    }
    gpuBatch(() => {
        gpuLaunch(fill, n, cells, others, s);
        gpuLaunch(fill, n, cells, others, s);
    });
    for (let i = 0; i < n; i++) {
        if (cells[i].count != 0 || cells[i].value != i * 0.5) {
            bad++;
        }
        if (others[i].count != 2 || others[i].value != 0) {
            bad++;
        }
    }

    // sum of i * 0.5 * 0.5
    const total = gpuReduce(weigh, n, cells, s);
    if (total != (n * (n - 1)) / 2 / 4) {
        bad++;
    }

    print(bad == 0 ? "classes: ok" : "classes: " + bad + " wrong");
}
