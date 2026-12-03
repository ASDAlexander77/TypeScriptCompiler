// Objects a kernel makes: in its methods, holding others, an accumulator a loop keeps, a subclass's override
class Vec3 {
    constructor(public x: number, public y: number, public z: number) {}
    add(o: Vec3): Vec3 {
        return new Vec3(this.x + o.x, this.y + o.y, this.z + o.z);
    }
    dot(o: Vec3): number {
        return this.x * o.x + this.y * o.y + this.z * o.z;
    }
}

class Ray {
    constructor(public origin: Vec3, public dir: Vec3) {}
}

class Shape {
    area(): number {
        return 0;
    }
}

class Square extends Shape {
    constructor(public side: number) {
        super();
    }
    area(): number {
        return this.side * this.side;
    }
}

@kernel
function k(i: int, out: number[]) {
    const ray = new Ray(new Vec3(i, 0, 0), new Vec3(0, 1, 0));
    let sum = new Vec3(0, 0, 0);
    for (let j = 0; j < 4; j++) {
        sum = sum.add(ray.dir);
    }
    const shape: Shape = i > 2 ? new Square(i) : new Shape();
    out[i] = sum.dot(ray.origin) + shape.area();
}

function main() {
    const out: number[] = [0, 0, 0, 0];
    gpuLaunch(k, 4, out);
    print(out);
}
