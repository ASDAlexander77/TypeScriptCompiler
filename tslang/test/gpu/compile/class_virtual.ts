// a kernel cannot call a method a subclass overrides: the call goes through the object's vtable, the CPU's
class Shape {
    size: number = 1;
    area(): number { return this.size; }
}

class Square extends Shape {
    area(): number { return this.size * this.size; }
}

@kernel
function areas(i: int, shapes: Shape[], out: number[]) {
    out[i] = shapes[i].area();
}

function main() {
    const shapes: Shape[] = [new Shape(), new Square()];
    const out: number[] = [0, 0];
    gpuLaunch(areas, 2, shapes, out);
}
