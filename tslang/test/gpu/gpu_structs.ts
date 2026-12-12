// Arrays of tuples as kernel arguments (docs/gpu.md): `[x: number, y: number][]` and
// `[number, int][]` hold their elements by value, one after another, as the GPU has them too. (Named tuples: an object type is a reference, an array of
// it given to a kernel waits for stage 5 of object-literal references.) A launch, gpuReduce,
// a GpuArray, a barrier kernel and a call on the CPU each take them. Needs a GPU and its driver, so it is not part
// of the test suite (test/gpu/CMakeLists.txt compiles kernels on these).
//
//   tslang --emit=exe gpu_structs.ts -o gpu_structs.exe     (or tslang --emit=jit gpu_structs.ts)

type Particle = [x: number, y: number, vx: number, vy: number];

// fields of every size, with the padding between them
type Mixed = [a: byte, b: number, c: float, d: boolean, e: int, f: short];

type Body = [pos: [x: number, y: number], mass: number];

@kernel
function step(i: int, ps: Particle[], dt: number) {
    ps[i].vy = ps[i].vy - 9.8 * dt;
    ps[i].x = ps[i].x + ps[i].vx * dt;
    ps[i].y = ps[i].y + ps[i].vy * dt;
}

@kernel
function mix(i: int, ms: Mixed[]) {
    ms[i].a = ms[i].a + 1;
    ms[i].b = ms[i].b * 2;
    ms[i].c = ms[i].c + 0.5;
    ms[i].d = !ms[i].d;
    ms[i].e = ms[i].e - i;
    ms[i].f = ms[i].f + 3;
}

@kernel
function pairs(i: int, ts: [number, int][]) {
    ts[i][0] = ts[i][0] * ts[i][1];
    ts[i][1] = i;
}

// a whole element written
@kernel
function place(i: int, ps: [x: number, y: number][]) {
    ps[i] = { x: i * 2, y: -i };
}

@kernel
function heavier(i: int, bodies: Body[]) {
    bodies[i].mass = bodies[i].mass + bodies[i].pos.x;
}

@kernel
function mass(i: int, bodies: Body[]): number {
    return bodies[i].mass;
}

// a barrier kernel: its threads past n write nothing, so the elements past n keep theirs
@kernel
function shifted(i: int, ps: Particle[]) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
    tile[t] = ps[i].x;
    gpuBarrier();
    ps[i].y = t < 255 ? tile[t + 1] : -1;
}

// arrays of 1-byte elements: booleans and bytes
@kernel
function flags(i: int, b: boolean[], bytes: byte[]) {
    b[i] = !b[i];
    bytes[i] = bytes[i] + 2;
}

function particles(count: int): Particle[] {
    const ps: Particle[] = [];
    for (let i = 0; i < count; i++) ps.push({ x: i, y: 100, vx: 1, vy: 0 });
    return ps;
}

function main() {
    const n = 10000;
    const ps = particles(n);
    const cpu = particles(n);
    for (let s = 0; s < 3; s++) {
        gpuLaunch(step, n, ps, 0.1);
        for (let i = 0; i < n; i++) step(i, cpu, 0.1);   // the same kernel on the CPU
    }
    let wrong = 0;
    for (let i = 0; i < n; i++)
        if (ps[i].x != cpu[i].x || ps[i].y != cpu[i].y || ps[i].vy != cpu[i].vy) wrong++;
    print("particles: ps[7] =", ps[7].x, ps[7].y, ps[7].vy, "wrong =", wrong);
    assert(wrong == 0 && ps[7].x == cpu[7].x);

    const ms: Mixed[] = [];
    for (let i = 0; i < 100; i++) ms.push({ a: i, b: i + 0.25, c: i, d: i % 3 == 0, e: 1000, f: -i });
    gpuLaunch(mix, 100, ms);
    wrong = 0;
    for (let i = 0; i < 100; i++) {
        const m = ms[i];
        if (m.a != i + 1 || m.b != (i + 0.25) * 2 || m.c != i + 0.5 || m.d != (i % 3 != 0) || m.e != 1000 - i ||
            m.f != -i + 3) wrong++;
    }
    print("mixed: ms[5] =", ms[5].a, ms[5].b, ms[5].c, ms[5].d, ms[5].e, ms[5].f, "wrong =", wrong);
    assert(wrong == 0);

    const ts: [number, int][] = [];
    for (let i = 0; i < 50; i++) ts.push([i + 0.5, 3]);
    gpuLaunch(pairs, 50, ts);
    wrong = 0;
    for (let i = 0; i < 50; i++) if (ts[i][0] != (i + 0.5) * 3 || ts[i][1] != i) wrong++;
    print("tuples: ts[4] =", ts[4][0], ts[4][1], "wrong =", wrong);
    assert(wrong == 0);

    const points: [x: number, y: number][] = [];
    for (let i = 0; i < 40; i++) points.push({ x: 0, y: 0 });
    gpuLaunch(place, 40, points);
    assert(points[39].x == 78 && points[39].y == -39 && points[0].y == 0);

    const bodies: Body[] = [];
    for (let i = 0; i < 64; i++) bodies.push({ pos: { x: i, y: 1 }, mass: 10 });
    gpuLaunch(heavier, 64, bodies);
    assert(bodies[3].mass == 13 && bodies[63].mass == 73 && bodies[3].pos.x == 3);
    const total = gpuReduce(mass, 64, bodies);
    print("bodies: total mass", total);
    assert(total == 64 * 10 + 63 * 64 / 2);

    // on the GPU across launches
    const onGpu = gpuArray(ps);
    for (let s = 0; s < 2; s++) gpuLaunch(step, n, onGpu, 0.1);
    gpuRead(onGpu, ps);
    for (let s = 0; s < 2; s++) for (let i = 0; i < n; i++) step(i, cpu, 0.1);
    wrong = 0;
    for (let i = 0; i < n; i++) if (ps[i].x != cpu[i].x || ps[i].y != cpu[i].y) wrong++;
    print("GpuArray: wrong =", wrong, "length", onGpu.length);
    assert(wrong == 0 && onGpu.length == n);
    gpuFree(onGpu);

    // 1000 threads of a barrier kernel, on 1300 particles: the last 300 keep y = 100
    const many = particles(1300);
    gpuLaunch(shifted, 1000, many);
    wrong = 0;
    for (let i = 0; i < 1300; i++) {
        const expected = i >= 1000 ? 100 : i % 256 == 255 ? -1 : i + 1;
        if (many[i].y != expected) wrong++;
    }
    print("barrier: many[999].y =", many[999].y, "wrong =", wrong);
    assert(wrong == 0);

    const b: boolean[] = [];
    const bytes: byte[] = [];
    for (let i = 0; i < 1000; i++) { b.push(i % 3 == 0); bytes.push(i % 100); }
    gpuLaunch(flags, 1000, b, bytes);
    wrong = 0;
    for (let i = 0; i < 1000; i++) if (b[i] != (i % 3 != 0) || bytes[i] != i % 100 + 2) wrong++;
    print("booleans and bytes: wrong =", wrong);
    assert(wrong == 0);

    print("structs: ok");
}
