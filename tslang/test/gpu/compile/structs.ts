// arrays of tuples (named tuples: object types are references until stage 5 of object-literal references), for every GPU: fields of each size (padding between them), nested, a whole
// element written, in a barrier kernel too; their element sizes in the launch's kinds (32, 16 | 0x10000 read only)
type Mixed = [a: byte, b: number, c: float, d: boolean, e: int];

@kernel
function mix(i: int, ms: Mixed[], ts: [number, int][]) {
    ms[i].a = ms[i].a + 1;
    ms[i].b = ms[i].b * ts[i][0];
    ms[i].d = !ms[i].d;
    ms[i].e = ts[i][1];
}

@kernel
function shifted(i: int, ps: [pos: [x: number, y: number], m: number][]) {
    const tile = gpuShared<number>(256);
    tile[gpuThreadIndex()] = ps[i].pos.x;
    gpuBarrier();
    ps[i].pos.y = tile[0];
    ps[i] = { pos: { x: 1, y: 2 }, m: ps[i].m };
}

function main() {
    const ms: Mixed[] = [{ a: 1, b: 2, c: 3, d: true, e: 5 }];
    const ts: [number, int][] = [[1, 2]];
    gpuLaunch(mix, 1, ms, ts);
    const ps: [pos: [x: number, y: number], m: number][] = [{ pos: { x: 1, y: 2 }, m: 3 }];
    gpuLaunch(shifted, 1, ps);
}
