// gpuMap to class objects (#1448): the results are objects of the class made on the CPU before the launch, and the
// kernels copy each value's fields into one (a base class's and a tuple's too), never storing an object a thread
// made. (gpuFold's, whose snippet needs the default library's Math, is run by hand: gpu_class_results.ts)
class Base {
    constructor(public id: int) {}
    weight(): number { return this.id; }
}

class Body extends Base {
    pair: [number, number] = [0, 0];
    constructor(id: int, public mass: number) { super(id); this.pair = [mass, mass * 2]; }
    weight(): number { return this.mass; }
}

class Vec {
    constructor(public x: number, public y: number) {}
}

function main() {
    const xs: number[] = [1, 2, 3, 4];
    const bodies = gpuMap(xs, (x: number, i: int) => new Body(i, x));
    const vs = gpuMap(gpuMap(xs, (x: number) => x * 2), (y: number) => new Vec(y, -y));
    const kept = gpuMap(gpuFilter(xs, (x: number) => x > 2), (x: number) => new Vec(x, 1));
    print(bodies[3].weight(), vs[1].y, kept.length);
}
