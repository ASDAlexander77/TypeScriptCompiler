// Arrays of class objects in fields (docs/gpu.md): `bodies: Body[]` goes to the GPU with its object, the objects it
// holds too, and a kernel may store into it (`s.bodies[0] = s.bodies[1]`): the CPU's array then holds the CPU's
// objects. Checked: a world's bodies moved (against the same calls on the CPU), a subclass in the array with its own
// method, a body two worlds share (one object), reordering in a kernel, a null element and a null stored, an empty
// array, and gpuBatch. Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt
// compiles kernels on these). It prints:
//
//   object fields: ok
//
//   tslang --emit=exe gpu_object_fields.ts -o gpu_object_fields.exe     (or tslang --emit=jit gpu_object_fields.ts)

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

// elements that may be null
class Slots {
    bodies: (Body | null)[] = [];
}

@kernel
function move(i: int, w: World) {
    w.bodies[i].step(w.dt);
}

// each thread swaps its pair of bodies (2i and 2i + 1)
@kernel
function swapPairs(i: int, w: World) {
    const a = w.bodies[2 * i];
    w.bodies[2 * i] = w.bodies[2 * i + 1];
    w.bodies[2 * i + 1] = a;
}

// the null elements count -1, the others their x; then element 0 becomes null
@kernel
function nulls(i: int, w: Slots, out: number[]) {
    const b = w.bodies[i];
    out[i] = b ? b.x : -1;
}

@kernel
function clearFirst(i: int, w: Slots) {
    w.bodies[0] = null;
}

@kernel
function count(i: int, w: World, out: number[]) {
    out[i] = w.bodies.length;
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 1000;
    const gpuWorld = new World();
    const cpuWorld = new World();
    for (let i = 0; i < n; i++) {
        gpuWorld.bodies.push(i % 3 == 0 ? new Heavy(i, 2) : new Body(i, 2));
        cpuWorld.bodies.push(i % 3 == 0 ? new Heavy(i, 2) : new Body(i, 2));
    }
    const first = gpuWorld.bodies[0];
    gpuLaunch(move, n, gpuWorld);
    for (let i = 0; i < n; i++) {
        move(i, cpuWorld);
    }
    let same = true;
    for (let i = 0; i < n; i++) {
        if (gpuWorld.bodies[i].x != cpuWorld.bodies[i].x) {
            same = false;
        }
    }
    check("move", same && gpuWorld.bodies[0] == first && gpuWorld.bodies[0].x == 0.1 && gpuWorld.bodies[1].x == 2);

    // one body in two worlds: moved twice, one object
    const shared = new Body(0, 1);
    const w1 = new World();
    const w2 = new World();
    w1.bodies = [shared];
    w2.bodies = [new Body(5, 0), shared];
    gpuLaunch(move, 1, w1);
    gpuLaunch(move, 2, w2);
    check("shared " + shared.x, shared.x == 1 && w2.bodies[1] == shared && w2.bodies[0].x == 5);

    const a = new Body(1, 0);
    const b = new Body(2, 0);
    const c = new Body(3, 0);
    const d = new Body(4, 0);
    const sw = new World();
    sw.bodies = [a, b, c, d];
    gpuLaunch(swapPairs, 2, sw);
    check("swap", sw.bodies[0] == b && sw.bodies[1] == a && sw.bodies[2] == d && sw.bodies[3] == c && a.x == 1);

    const nw = new Slots();
    const out: number[] = [0, 0, 0];
    nw.bodies = [new Body(7, 0), null, new Body(9, 0)];
    gpuLaunch(nulls, 3, nw, out);
    check("null element", out[0] == 7 && out[1] == -1 && out[2] == 9);
    gpuLaunch(clearFirst, 1, nw);
    const third = nw.bodies[2];
    check("null stored", nw.bodies[0] == null && third != null && third.x == 9);

    const ew = new World();
    const one: number[] = [-1];
    gpuLaunch(count, 1, ew, one);
    check("empty", one[0] == 0);

    // inside gpuBatch: the world, its array and its bodies stay on the GPU, and come back at the end
    const bw = new World();
    bw.dt = 1;
    for (let i = 0; i < n; i++) {
        bw.bodies.push(new Body(0, 1));
    }
    gpuBatch(() => {
        for (let s = 0; s < 10; s++) {
            gpuLaunch(move, n, bw);
        }
        gpuLaunch(swapPairs, n / 2, bw);
    });
    check("batch " + bw.bodies[0].x, bw.bodies[0].x == 10 && bw.bodies[n - 1].x == 10 && bw.bodies.length == n);

    print(wrong == 0 ? "object fields: ok" : "object fields: wrong " + wrong);
}
