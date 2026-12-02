// a kernel calls a method a subclass overrides: each object's own, chosen by its vtable, the CPU's address of which
// the runtime is given (with each class's size, so that a Square is copied whole into the GPU)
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
