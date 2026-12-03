// Objects a kernel makes (docs/gpu.md): `new Vec3(...)` in a kernel and in the methods it calls, objects holding
// others, an accumulator a loop keeps for its next pass (`sum = sum.add(v)`), a loop's own temporaries, two
// variables swapped across passes, a subclass's overridden method on an object made on the GPU, and an arrow kernel
// making them. Checked against the same code on the CPU. Needs a GPU and its driver, so it is not part of the test
// suite (test/gpu/CMakeLists.txt compiles kernels on these). It prints:
//
//   objects: ok
//
//   tslang --emit=exe gpu_objects.ts -o gpu_objects.exe     (or tslang --emit=jit gpu_objects.ts)

class Vec3 {
    constructor(public x: number, public y: number, public z: number) {}
    add(o: Vec3): Vec3 {
        return new Vec3(this.x + o.x, this.y + o.y, this.z + o.z);
    }
    scale(s: number): Vec3 {
        return new Vec3(this.x * s, this.y * s, this.z * s);
    }
    dot(o: Vec3): number {
        return this.x * o.x + this.y * o.y + this.z * o.z;
    }
    length(): number {
        return Math.sqrt(this.dot(this));
    }
}

class Ray {
    constructor(public origin: Vec3, public dir: Vec3) {}
    at(t: number): Vec3 {
        return this.origin.add(this.dir.scale(t));
    }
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

class Circle extends Shape {
    constructor(public r: number) {
        super();
    }
    area(): number {
        return 3 * this.r * this.r;
    }
}

function shapeOf(i: int): Shape {
    return i % 2 == 0 ? new Square(i) : new Circle(i);
}

@kernel
function rays(i: int, out: number[]) {
    const ray = new Ray(new Vec3(i, 0, 0), new Vec3(0, 1, 2));
    const p = ray.at(2);
    out[i] = p.x + p.y * 10 + p.z * 100 + p.length();
}

@kernel
function accumulate(i: int, out: number[]) {
    let sum = new Vec3(0, 0, 0);
    for (let k = 0; k < 10; k++) {
        const step = new Vec3(k, i, 1);
        sum = sum.add(step.scale(2));
    }
    out[i] = sum.x + sum.y * 1000 + sum.z * 1000000;
}

@kernel
function swaps(i: int, out: number[]) {
    let a = new Vec3(1, 0, 0);
    let b = new Vec3(0, 1, 0);
    for (let k = 0; k < i % 5; k++) {
        const t = a;
        a = b.add(new Vec3(0, 0, k));
        b = t;
    }
    out[i] = a.x + a.y * 10 + a.z * 100 + b.x * 1000 + b.y * 10000 + b.z * 100000;
}

@kernel
function areas(i: int, out: number[]) {
    out[i] = shapeOf(i).area();
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 1000;
    for (const [name, kernel] of [["rays", rays], ["accumulate", accumulate], ["swaps", swaps], ["areas", areas]] as [string, (i: int, out: number[]) => void][]) {
        const gpu: number[] = [];
        const cpu: number[] = [];
        for (let i = 0; i < n; i++) {
            gpu.push(-1);
            cpu.push(-1);
        }
        if (name == "rays") gpuLaunch(rays, n, gpu);
        else if (name == "accumulate") gpuLaunch(accumulate, n, gpu);
        else if (name == "swaps") gpuLaunch(swaps, n, gpu);
        else gpuLaunch(areas, n, gpu);
        let bad = 0;
        for (let i = 0; i < n; i++) {
            kernel(i, cpu);
            if (gpu[i] != cpu[i]) bad++;
        }
        check(name + " " + bad + " " + gpu[7] + " " + cpu[7], bad == 0);
    }

    // an arrow kernel making them
    const lengths: number[] = [];
    for (let i = 0; i < n; i++) lengths.push(0);
    const offset = new Vec3(3, 4, 0);
    const shift = 1;
    gpuLaunch((i: int) => {
        lengths[i] = new Vec3(i + shift, 0, 0).add(new Vec3(-shift, 0, 0)).length();
    }, n);
    check("arrow " + lengths[5], lengths[5] == 5 && lengths[n - 1] == n - 1 && offset.length() == 5);

    print(wrong == 0 ? "objects: ok" : "objects: wrong " + wrong);
}
