// arrays of an object type given to a kernel (object-literal references stage 5): the kernel has each object's fields
// as a tuple, by value (nested object types too), and the launch copies them into a new array and back into the same
// objects after it; the copies' element sizes in the launch's kinds, per launch (16 | 0x20000, 24 | 0x20000)
@kernel
function k(i: int, ps: { x: number, y: number }[]) {
    ps[i].y = ps[i].x + i;
}

@kernel
function nested(i: int, bs: { pos: { x: number, y: number }, mass: number }[]) {
    bs[i].pos.x = bs[i].pos.x + bs[i].mass;
    bs[i] = { pos: { x: bs[i].pos.x, y: 0 }, mass: bs[i].mass * 2 };
}

function main() {
    const ps: { x: number, y: number }[] = [{ x: 1, y: 0 }];
    gpuLaunch(k, 1, ps);
    const bs: { pos: { x: number, y: number }, mass: number }[] = [{ pos: { x: 1, y: 2 }, mass: 3 }];
    gpuLaunch(nested, 1, bs);
}
