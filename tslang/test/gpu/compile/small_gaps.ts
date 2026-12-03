// `instanceof` of objects the launch gives and the kernel makes, print of literal texts, and arrays of a constant
// length on the thread's stack: all compile for the GPU (gpu_small_gaps.ts runs them)
class Shape {
    area(): number {
        return 0;
    }
}

class Square extends Shape {
    constructor(public side: number) {
        super();
    }
}

class Circle extends Shape {
    constructor(public r: number) {
        super();
    }
}

function shapeOf(i: int): Shape {
    return i % 3 == 0 ? new Square(i) : i % 3 == 1 ? new Circle(i) : new Shape();
}

@kernel
function k(i: int, shapes: Shape[], out: number[]) {
    const made = shapeOf(i);
    const window = new Array<number>(9);
    const weights = [1, 2, 3];
    const seen: boolean[] = new Array(4);
    seen[i % 4] = shapes[i] instanceof Square;
    window[i % 9] = made instanceof Circle ? weights[1] : weights[2];
    if (i == 0) print("thread", i, seen[0] ? "square" : "other");
    out[i] = window[i % 9];
}

function main() {
    const shapes: Shape[] = [new Square(1), new Circle(1), new Shape()];
    const out: number[] = [0, 0, 0];
    gpuLaunch(k, 3, shapes, out);
}
