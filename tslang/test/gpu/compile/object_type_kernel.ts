// an array of an object type given to a kernel: an array of objects since object-literal references (#1205), which a
// kernel takes from the design's stage 5; until then an error naming the named tuple to give
@kernel
function k(i: int, ps: { x: number, y: number }[]) {
    ps[i].y = i;
}

function main() {
    const ps: { x: number, y: number }[] = [{ x: 0, y: 0 }];
    gpuLaunch(k, 1, ps);
}
