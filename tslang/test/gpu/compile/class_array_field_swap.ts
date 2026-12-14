// a kernel puts another array into a field that holds one: under -mm=rc the launch gives the runtime the field's
// offset and its array type's tag (__tslang_gpu_field), and the copy back counts it
class Box {
    xs: number[] = [1, 2];
}

@kernel
function k(i: int, bs: Box[]) {
    if (i == 0) {
        const t = bs[0].xs;
        bs[0].xs = bs[1].xs;
        bs[1].xs = t;
    }
}

function main() {
    const bs: Box[] = [new Box(), new Box()];
    gpuLaunch(k, 1, bs);
}
