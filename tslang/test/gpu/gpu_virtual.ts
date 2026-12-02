// Methods a subclass overrides, called in a kernel (docs/gpu.md): each object's own, as on the CPU, chosen by its
// class; a method that calls one, a subclass that does not override, a method that changes the object's fields, and
// one object given alone. Needs a GPU and its driver, so it is not part of the test suite
// (test/gpu/CMakeLists.txt compiles kernels on these). It prints:
//
//   virtual: ok
//
//   tslang --emit=exe gpu_virtual.ts -o gpu_virtual.exe     (or tslang --emit=jit gpu_virtual.ts)

class Shape {
    area: number = 0;
    steps: int = 0;

    size(): number {
        return 0;
    }

    // not overridden: it calls the one the object's class has
    measure() {
        this.area = this.size() * 2;
    }

    step(dt: number) {
        this.steps = this.steps + 1;
    }
}

class Square extends Shape {
    side: number;

    constructor(side: number) {
        super();
        this.side = side;
    }

    size(): number {
        return this.side * this.side;
    }

    step(dt: number) {
        this.side = this.side + dt;
        this.steps = this.steps + 10;
    }
}

class Circle extends Shape {
    r: number;

    constructor(r: number) {
        super();
        this.r = r;
    }

    size(): number {
        return 3 * this.r * this.r;
    }
}

// overrides nothing: Circle's methods
class Ring extends Circle {
    hole: number = 0.5;
}

class Rect extends Square {
    other: number;

    constructor(side: number, other: number) {
        super(side);
        this.other = other;
    }

    size(): number {
        return this.side * this.other;
    }
}

@kernel
function measure(i: int, shapes: Shape[]) {
    shapes[i].measure();
}

@kernel
function step(i: int, shapes: Shape[], dt: number) {
    shapes[i].step(dt);
}

@kernel
function grow(i: int, square: Square, out: number[]) {
    out[i] = square.size() + i;
}

function make(): Shape[] {
    const shapes: Shape[] = [];
    for (let i = 0; i < 100; i++) {
        switch (i % 5) {
            case 0: shapes.push(new Shape()); break;
            case 1: shapes.push(new Square(i)); break;
            case 2: shapes.push(new Circle(i)); break;
            case 3: shapes.push(new Ring(i)); break;
            default: shapes.push(new Rect(i, 2)); break;
        }
    }

    return shapes;
}

function main() {
    const gpu = make();
    const cpu = make();
    gpuLaunch(measure, gpu.length, gpu);
    gpuLaunch(step, gpu.length, gpu, 0.5);
    for (let i = 0; i < cpu.length; i++) {
        measure(i, cpu);
        step(i, cpu, 0.5);
    }

    let wrong = 0;
    for (let i = 0; i < cpu.length; i++) {
        if (gpu[i].area != cpu[i].area || gpu[i].steps != cpu[i].steps || gpu[i].size() != cpu[i].size()) {
            print("shape", i, "gpu", gpu[i].area, gpu[i].steps, "cpu", cpu[i].area, cpu[i].steps);
            wrong++;
        }
    }

    // a Rect given as the Square it is
    const out: number[] = [0, 0, 0, 0];
    gpuLaunch(grow, out.length, new Rect(3, 4), out);
    if (out[0] != 12 || out[3] != 15) {
        print("grow", out[0], out[3]);
        wrong++;
    }

    print(wrong == 0 ? "virtual: ok" : "virtual: wrong");
}
