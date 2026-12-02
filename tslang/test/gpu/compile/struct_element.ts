// a tuple with a string in it is the CPU's: not for a kernel
@kernel
function k(i: int, ps: { x: number, name: string }[]) {
    ps[i].x = i;
}

function main() {
    const ps: { x: number, name: string }[] = [{ x: 1, name: "a" }];
    gpuLaunch(k, 1, ps);
}
