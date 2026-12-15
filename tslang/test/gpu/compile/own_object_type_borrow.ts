// -mm=own: a borrow of an element of an object type's array, and of an object in its fields, stays good across a
// launch - the copy back (MLIRGenImpl::gpuObjectArrayCopiers' `.gpu_unpack_<n>`) writes fields into the objects the
// array holds and frees none (gpu_object_types.ts's `first` and `pos3`)
type Particle = { x: number, y: number, vx: number };
type Body = { pos: { x: number, y: number }, mass: number };

@kernel
function step(i: int, ps: Particle[]) {
    ps[i].x = ps[i].x + ps[i].vx;
}

@kernel
function heavier(i: int, bs: Body[]) {
    bs[i].pos.x = bs[i].pos.x + bs[i].mass;
}

function main() {
    const ps: Particle[] = [];
    for (let i = 0; i < 100; i++) ps.push({ x: i, y: 0, vx: 0.5 });
    const first = ps[10];
    gpuLaunch(step, ps.length, ps);
    print(first.x);

    const bs: Body[] = [];
    for (let i = 0; i < 64; i++) bs.push({ pos: { x: i, y: 1 }, mass: 10 });
    const pos3 = bs[3].pos;
    gpuLaunch(heavier, bs.length, bs);
    print(pos3.x);
}
