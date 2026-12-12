// Arrays of an object type as kernel arguments (docs/gpu.md, object-literal references stage 5): an object type is a
// reference, so `{ x: number, y: number }[]` holds objects; the kernel has each object's fields as a tuple, by value,
// copied into a new array for the launch and back into the same objects after it (nested object types too). A
// launch, gpuReduce, a @gpu call and launches inside gpuBatch each take them. Needs a GPU and its driver, so it is not
// part of the test suite (test/gpu/CMakeLists.txt compiles kernels like these: compile/object_type_kernel.ts).
//
//   tslang --emit=exe gpu_object_types.ts -o gpu_object_types.exe     (or tslang --emit=jit gpu_object_types.ts)

type Particle = { x: number, y: number, vx: number };
type Body = { pos: { x: number, y: number }, mass: number };

@kernel
function step(i: int, ps: Particle[]) {
    ps[i].x = ps[i].x + ps[i].vx;
    ps[i].y = i * 2;
}

@kernel
function heavier(i: int, bs: Body[]) {
    bs[i].pos.x = bs[i].pos.x + bs[i].mass;
    bs[i] = { pos: { x: bs[i].pos.x, y: -1 }, mass: bs[i].mass * 2 };
}

@kernel
function weight(i: int, bs: Body[]): number {
    return bs[i].mass;
}

@gpu
function drift(i: int, ps: Particle[], by: number) {
    ps[i].vx = ps[i].vx + by;
}

function main() {
    const ps: Particle[] = [];
    for (let i = 0; i < 10000; i++) ps.push({ x: i, y: 0, vx: 0.5 });
    const first = ps[10];
    gpuLaunch(step, ps.length, ps);
    assert(ps[10].x == 10.5 && ps[10].y == 20, "step");
    assert(first === ps[10] && first.x == 10.5, "the same object, with the kernel's writes");
    assert(ps[9999].x == 9999.5 && ps[9999].y == 19998, "the last");

    const bs: Body[] = [];
    for (let i = 0; i < 64; i++) bs.push({ pos: { x: i, y: 1 }, mass: 10 });
    const pos3 = bs[3].pos;
    gpuLaunch(heavier, bs.length, bs);
    assert(bs[3].pos.x == 13 && bs[3].pos.y == -1 && bs[3].mass == 20, "nested");
    assert(pos3 === bs[3].pos && pos3.x == 13, "a nested object is the same object, with the kernel's writes");

    assert(gpuReduce(weight, bs.length, bs) == 64 * 20, "gpuReduce");

    drift(ps.length, ps, 1);
    assert(ps[10].vx == 1.5, "@gpu");

    gpuBatch(() => {
        gpuLaunch(step, ps.length, ps);
        gpuLaunch(step, ps.length, ps);
    });
    assert(ps[10].x == 13.5, "two launches in a batch");

    print("done.");
}
