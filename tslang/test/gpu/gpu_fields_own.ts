// gpu_fields.ts under -mm=own (docs/gpu.md's own section): the same kernels and checks, but no array is held by two
// fields at once (gc's `shared` gives b a's array, a second owner own cannot give it: here b has an array of its own),
// and the Bag moved into `hs` is read there.
//
// Arrays in class objects' fields (docs/gpu.md): `verts: number[]` goes to the GPU with its object, elements and
// all, and comes back after the kernel. Checked against the same calls on the CPU: a mesh's vertices scaled, each
// particle's own trail written, an array two objects share (one copy, as on the CPU), an array that is also an
// argument, a base class's array, an array of tuples, an empty one, and launches inside gpuBatch. Needs a GPU and its
// driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on these). It prints:
//
//   fields: ok
//
//   tslang --emit=exe -mm=own gpu_fields_own.ts -o gpu_fields_own.exe

class Mesh {
    scale: number = 2;
    verts: number[] = [];
    ids: int[] = [];
}

class Particle {
    x: number = 0;
    trail: number[] = [0, 0, 0, 0];

    constructor(x: number) {
        this.x = x;
    }
}

class Base {
    values: number[] = [];
}

class Derived extends Base {
    offset: number = 100;
}

class Path {
    points: [number, number][] = [];
}

// a subclass's own array, its object where the base class is (a Bag in a Holder[]): its methods use it
class Holder {
    n: number = 1;

    total(): number {
        return this.n;
    }

    bump() {
        this.n = this.n + 1;
    }
}

class Bag extends Holder {
    items: number[] = [];

    total(): number {
        return this.items[0] + this.items[1];
    }

    bump() {
        this.items[0] = this.items[0] + 1;
    }
}

@kernel
function totals(i: int, hs: Holder[], out: number[]) {
    hs[i].bump();
    out[i] = hs[i].total();
}

@kernel
function scaleMesh(i: int, m: Mesh) {
    m.verts[i] = m.verts[i] * m.scale + m.ids[i];
}

@kernel
function trails(i: int, ps: Particle[]) {
    const p = ps[i];
    for (let j = 0; j < 4; j++) {
        p.trail[j] = p.x * 10 + j;
    }
}

// a and b hold the same array: each thread adds 1 through a and 2 through b, to elements of its own
@kernel
function shared(i: int, a: Mesh, b: Mesh) {
    a.verts[i] = a.verts[i] + 1;
    b.verts[i] = b.verts[i] + 2;
}

// the array is m's field and the argument too
@kernel
function both(i: int, m: Mesh, verts: number[]) {
    verts[i] = verts[i] + 1;
    m.verts[i] = m.verts[i] * 10;
}

@kernel
function addOne(i: int, a: number[]) {
    a[i] = a[i] + 1;
}

@kernel
function derived(i: int, d: Derived) {
    d.values[i] = d.values[i] + d.offset;
}

@kernel
function path(i: int, p: Path) {
    const point = p.points[i];
    p.points[i] = [point[1], point[0] + i];
}

@kernel
function empty(i: int, m: Mesh, out: number[]) {
    out[i] = m.verts.length + m.ids.length;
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
    const gpuMesh = new Mesh();
    const cpuMesh = new Mesh();
    for (let i = 0; i < n; i++) {
        gpuMesh.verts.push(i);
        cpuMesh.verts.push(i);
        gpuMesh.ids.push(i % 7);
        cpuMesh.ids.push(i % 7);
    }
    gpuLaunch(scaleMesh, n, gpuMesh);
    for (let i = 0; i < n; i++) {
        scaleMesh(i, cpuMesh);
    }
    let same = true;
    for (let i = 0; i < n; i++) {
        if (gpuMesh.verts[i] != cpuMesh.verts[i]) {
            same = false;
        }
    }
    check("mesh", same && gpuMesh.verts.length == n);

    const ps: Particle[] = [];
    for (let i = 0; i < 100; i++) {
        ps.push(new Particle(i));
    }
    gpuLaunch(trails, ps.length, ps);
    check("trails", ps[0].trail[3] == 3 && ps[42].trail[0] == 420 && ps[99].trail[2] == 992);

    const a = new Mesh();
    const b = new Mesh();
    a.verts = [10, 20, 30];
    b.verts = [40, 50, 60];
    gpuLaunch(shared, 3, a, b);
    check("shared", a.verts[0] == 11 && a.verts[2] == 31 && b.verts[0] == 42 && b.verts[2] == 62);

    const m = new Mesh();
    m.verts = [1, 2, 3, 4];
    gpuLaunch(both, 4, m, m.verts);
    // the thread's two writes are of one element: the field's write is the later one
    check("both", m.verts[0] == 20 && m.verts[3] == 50);

    const d = new Derived();
    d.values = [1, 2, 3];
    gpuLaunch(derived, 3, d);
    check("derived", d.values[0] == 101 && d.values[2] == 103);

    const p = new Path();
    p.points = [[1, 2], [3, 4], [5, 6]];
    gpuLaunch(path, 3, p);
    check("path", p.points[0][0] == 2 && p.points[0][1] == 1 && p.points[2][0] == 6 && p.points[2][1] == 7);

    const e = new Mesh();
    const out: number[] = [-1];
    gpuLaunch(empty, 1, e, out);
    check("empty", out[0] == 0);

    const bag = new Bag();
    bag.items = [5, 6];
    const hs: Holder[] = [new Holder(), bag, new Holder()];
    const totalsOut: number[] = [0, 0, 0];
    gpuLaunch(totals, 3, hs, totalsOut);
    check("subclass " + totalsOut[1], totalsOut[0] == 2 && totalsOut[1] == 12 && (hs[1] as Bag).items[0] == 6 && hs[2].n == 2);

    // inside gpuBatch: the arrays stay on the GPU with their objects, and come back at its end
    const bm = new Mesh();
    bm.scale = 1;
    for (let i = 0; i < n; i++) {
        bm.verts.push(1);
        bm.ids.push(1);
    }
    const counts: number[] = [];
    for (let i = 0; i < n; i++) {
        counts.push(0);
    }
    gpuBatch(() => {
        for (let s = 0; s < 10; s++) {
            gpuLaunch(scaleMesh, n, bm);
        }
        // the field's array as an argument too, in the batch
        gpuLaunch(both, n, bm, bm.verts);
    });
    // 10 times v * 1 + 1, then (v + 1) * 10, on one copy
    check("batch " + bm.verts[0], bm.verts[0] == 120 && bm.verts[n - 1] == 120);

    // the other way round: the array kept as an argument first, then reached through a field
    const rm = new Mesh();
    rm.scale = 3;
    for (let i = 0; i < n; i++) {
        rm.verts.push(i);
        rm.ids.push(0);
    }
    gpuBatch(() => {
        gpuLaunch(addOne, n, rm.verts);
        gpuLaunch(scaleMesh, n, rm);
        gpuLaunch(addOne, n, rm.verts);
    });
    check("batch argument first " + rm.verts[5], rm.verts[5] == 19 && rm.verts[n - 1] == n * 3 + 1);

    print(wrong == 0 ? "fields: ok" : "fields: wrong " + wrong);
}
