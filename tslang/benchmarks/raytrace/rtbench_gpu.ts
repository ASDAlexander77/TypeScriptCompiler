// The ray tracer of rtbench.ts on the GPU (docs/gpu.md): one thread per pixel, launched as an arrow kernel that
// uses the program's scene. The things and their surfaces are classes whose methods the subclasses override
// (Sphere and Plane, Shiny and Checkerboard), each pixel's vectors and colors are Vec3 objects the kernel makes, and
// the reflections are a loop (a GPU kernel does not recurse), the colors added back to front as the recursion adds
// them. The same function renders a pixel on the CPU, so the program times both and checks that they agree; the
// scene and the checksum at 512x512 (38837369) are rtbench.ts's. It renders 2048x2048 on the GPU too, and writes
// the GPU's 512x512 picture to rtbench_gpu.ppm.
//
//   tslang --emit=exe --opt --opt_level=3 rtbench_gpu.ts -o rtbench_gpu.exe

class Vec3 {
    constructor(public x: number, public y: number, public z: number) {}

    static times(k: number, v: Vec3) { return new Vec3(k * v.x, k * v.y, k * v.z); }
    static minus(v1: Vec3, v2: Vec3) { return new Vec3(v1.x - v2.x, v1.y - v2.y, v1.z - v2.z); }
    static plus(v1: Vec3, v2: Vec3) { return new Vec3(v1.x + v2.x, v1.y + v2.y, v1.z + v2.z); }
    static dot(v1: Vec3, v2: Vec3) { return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z; }
    static mag(v: Vec3) { return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
    static norm(v: Vec3) {
        const mag = Vec3.mag(v);
        const div = (mag === 0) ? Infinity : 1.0 / mag;
        return Vec3.times(div, v);
    }
    static cross(v1: Vec3, v2: Vec3) {
        return new Vec3(v1.y * v2.z - v1.z * v2.y, v1.z * v2.x - v1.x * v2.z, v1.x * v2.y - v1.y * v2.x);
    }

    // as colors: r, g, b
    static scale(k: number, c: Vec3) { return new Vec3(k * c.x, k * c.y, k * c.z); }
    static mul(c1: Vec3, c2: Vec3) { return new Vec3(c1.x * c2.x, c1.y * c2.y, c1.z * c2.z); }
}

class Surface {
    diffuse(pos: Vec3): Vec3 { return new Vec3(1.0, 1.0, 1.0); }
    specular(): Vec3 { return new Vec3(0.5, 0.5, 0.5); }
    reflect(pos: Vec3): number { return 0.7; }
    roughness(): number { return 250.0; }
}

class Shiny extends Surface {}

class Checkerboard extends Surface {
    whiteSquare(pos: Vec3) { return (Math.floor(pos.z) + Math.floor(pos.x)) % 2 !== 0; }
    diffuse(pos: Vec3): Vec3 { return this.whiteSquare(pos) ? new Vec3(1.0, 1.0, 1.0) : new Vec3(0.0, 0.0, 0.0); }
    specular(): Vec3 { return new Vec3(1.0, 1.0, 1.0); }
    reflect(pos: Vec3): number { return this.whiteSquare(pos) ? 0.1 : 0.7; }
    roughness(): number { return 150.0; }
}

class Thing {
    constructor(public surface: Surface) {}
    // the distance along the ray to the thing, or Infinity when the ray misses it
    intersect(start: Vec3, dir: Vec3): number { return Infinity; }
    normal(pos: Vec3): Vec3 { return pos; }
}

class Sphere extends Thing {
    radius2: number;
    constructor(public center: Vec3, radius: number, surface: Surface) {
        super(surface);
        this.radius2 = radius * radius;
    }

    intersect(start: Vec3, dir: Vec3): number {
        const eo = Vec3.minus(this.center, start);
        const v = Vec3.dot(eo, dir);
        let dist = 0.0;
        if (v >= 0) {
            const disc = this.radius2 - (Vec3.dot(eo, eo) - v * v);
            if (disc >= 0) {
                dist = v - Math.sqrt(disc);
            }
        }
        return dist === 0 ? Infinity : dist;
    }

    normal(pos: Vec3): Vec3 { return Vec3.norm(Vec3.minus(pos, this.center)); }
}

class Plane extends Thing {
    constructor(public norm: Vec3, public offset: number, surface: Surface) {
        super(surface);
    }

    intersect(start: Vec3, dir: Vec3): number {
        const denom = Vec3.dot(this.norm, dir);
        if (denom > 0) {
            return Infinity;
        }
        return (Vec3.dot(this.norm, start) + this.offset) / (-denom);
    }

    normal(pos: Vec3): Vec3 { return this.norm; }
}

class Light {
    constructor(public pos: Vec3, public color: Vec3) {}
}

class Camera {
    forward: Vec3;
    right: Vec3;
    up: Vec3;

    constructor(public pos: Vec3, lookAt: Vec3) {
        const down = new Vec3(0.0, -1.0, 0.0);
        this.forward = Vec3.norm(Vec3.minus(lookAt, this.pos));
        this.right = Vec3.times(1.5, Vec3.norm(Vec3.cross(this.forward, down)));
        this.up = Vec3.times(1.5, Vec3.norm(Vec3.cross(this.forward, this.right)));
    }
}

const maxDepth = 5;

// the nearest thing along the ray (its index) and the distance to it; Infinity when it hits none
function nearest(start: Vec3, dir: Vec3, things: Thing[], hit: number[]) {
    let closest = Infinity;
    let index = 0;
    for (let i = 0; i < things.length; i++) {
        const dist = things[i].intersect(start, dir);
        if (dist < closest) {
            index = i;
            closest = dist;
        }
    }
    hit[0] = index;
    hit[1] = closest;
}

function naturalColor(thing: Thing, pos: Vec3, norm: Vec3, rd: Vec3, things: Thing[], lights: Light[]): Vec3 {
    const surface = thing.surface;
    const hit: number[] = [0, 0];
    let col = new Vec3(0.0, 0.0, 0.0);
    for (let i = 0; i < lights.length; i++) {
        const light = lights[i];
        const ldis = Vec3.minus(light.pos, pos);
        const livec = Vec3.norm(ldis);
        // in shadow: something is nearer along the ray to the light than the light itself
        nearest(pos, livec, things, hit);
        if (hit[1] <= Vec3.mag(ldis)) {
            continue;
        }

        const illum = Vec3.dot(livec, norm);
        const lcolor = (illum > 0) ? Vec3.scale(illum, light.color) : new Vec3(0.0, 0.0, 0.0);
        const spec = Vec3.dot(livec, Vec3.norm(rd));
        const scolor = (spec > 0) ? Vec3.scale(Math.pow(spec, surface.roughness()), light.color) : new Vec3(0.0, 0.0, 0.0);
        col = Vec3.plus(col, Vec3.plus(Vec3.mul(surface.diffuse(pos), lcolor), Vec3.mul(surface.specular(), scolor)));
    }

    return col;
}

function legalize(d: number) {
    return d > 1 ? 1 : d;
}

// pixel i of a size x size picture: the sum of its red, green and blue in 0..255
function pixel(i: int, size: int, things: Thing[], lights: Light[], camera: Camera): number {
    const x = i % size;
    const y = (i - x) / size;
    const recenterX = (x - (size / 2.0)) / 2.0 / size;
    const recenterY = -(y - (size / 2.0)) / 2.0 / size;
    let start = camera.pos;
    let dir = Vec3.norm(Vec3.plus(camera.forward, Vec3.plus(Vec3.times(recenterX, camera.right), Vec3.times(recenterY, camera.up))));

    // each bounce's own color and how much of the next it reflects; the last one's next is grey, or the
    // background (black) where a ray hits nothing
    const naturalR: number[] = [0, 0, 0, 0, 0, 0];
    const naturalG: number[] = [0, 0, 0, 0, 0, 0];
    const naturalB: number[] = [0, 0, 0, 0, 0, 0];
    const reflects: number[] = [0, 0, 0, 0, 0, 0];
    const hit: number[] = [0, 0];
    let bounces = 0;
    let last = 0.0;
    for (let depth = 0; depth <= maxDepth; depth++) {
        nearest(start, dir, things, hit);
        if (hit[1] === Infinity) {
            break;
        }

        const index: int = hit[0];
        const thing = things[index];
        const pos = Vec3.plus(Vec3.times(hit[1], dir), start);
        const normal = thing.normal(pos);
        const reflectDir = Vec3.minus(dir, Vec3.times(2, Vec3.times(Vec3.dot(normal, dir), normal)));
        const natural = naturalColor(thing, pos, normal, reflectDir, things, lights);
        // (the background, black, added first as rtbench.ts adds it)
        naturalR[bounces] = 0.0 + natural.x;
        naturalG[bounces] = 0.0 + natural.y;
        naturalB[bounces] = 0.0 + natural.z;
        reflects[bounces] = thing.surface.reflect(pos);
        bounces++;
        if (depth >= maxDepth) {
            last = 0.5;
            break;
        }

        start = pos;
        dir = reflectDir;
    }

    // natural + reflect * (the next bounce's color), from the last bounce back
    let r = last;
    let g = last;
    let b = last;
    for (let k = bounces - 1; k >= 0; k--) {
        if (k < bounces - 1 || last == 0.0) {
            r = reflects[k] * r;
            g = reflects[k] * g;
            b = reflects[k] * b;
        }
        r = naturalR[k] + r;
        g = naturalG[k] + g;
        b = naturalB[k] + b;
    }

    // its color, packed: red * 65536 + green * 256 + blue
    return Math.floor(legalize(r) * 255) * 65536 + Math.floor(legalize(g) * 255) * 256 + Math.floor(legalize(b) * 255);
}

// a packed color's red + green + blue: rtbench.ts's checksum adds those up
function channels(color: number): number {
    const red = Math.floor(color / 65536);
    const green = Math.floor(color / 256) % 256;
    return red + green + color % 256;
}

// the picture as a binary PPM (P6), which most image viewers open
function writePpm(path: string, size: int, pixels: number[]) {
    const header = "P6\n" + size + " " + size + "\n255\n";
    const bytes = new Uint8Array(header.length + pixels.length * 3);
    for (let i = 0; i < header.length; i++) bytes[i] = header.charCodeAt(i);
    for (let i = 0; i < pixels.length; i++) {
        const color = pixels[i];
        const at = header.length + i * 3;
        bytes[at] = Math.floor(color / 65536);
        bytes[at + 1] = Math.floor(color / 256) % 256;
        bytes[at + 2] = color % 256;
    }
    fs.writeFileSync(path, bytes);
}

// the picture on the GPU: its pixels, timed (the best of 5 launches; the first also starts the driver and has it
// compile the kernel, so it is timed apart)
function renderOnGpu(size: int, things: Thing[], lights: Light[], camera: Camera, pixels: number[]) {
    const n = size * size;
    pixels.length = n;
    const firstMs = gpuTime(() => {
        gpuLaunch((i: int) => {
            pixels[i] = pixel(i, size, things, lights, camera);
        }, n);
    });
    let bestMs = Infinity;
    for (let round = 0; round < 5; round++) {
        const ms = gpuTime(() => {
            gpuLaunch((i: int) => {
                pixels[i] = pixel(i, size, things, lights, camera);
            }, n);
        });
        if (ms < bestMs) bestMs = ms;
    }
    return [firstMs, bestMs];
}

function main() {
    const things: Thing[] = [
        new Plane(new Vec3(0.0, 1.0, 0.0), 0.0, new Checkerboard()),
        new Sphere(new Vec3(0.0, 1.0, -0.25), 1.0, new Shiny()),
        new Sphere(new Vec3(-6, 3.0, -5.0), 1.0, new Shiny()),
        new Sphere(new Vec3(-1.0, 0.5, 1.5), 0.5, new Shiny())];
    const lights: Light[] = [
        new Light(new Vec3(-2.0, 2.5, 0.0), new Vec3(0.49, 0.07, 0.07)),
        new Light(new Vec3(1.5, 2.5, 1.5), new Vec3(0.07, 0.07, 0.49)),
        new Light(new Vec3(1.5, 2.5, -1.5), new Vec3(0.07, 0.49, 0.071)),
        new Light(new Vec3(0.0, 3.5, 0.0), new Vec3(0.21, 0.21, 0.35))];
    const camera = new Camera(new Vec3(3.0, 2.0, 4.0), new Vec3(-1.0, 0.5, 0.0));

    // 512x512 on both, the same function for a pixel
    const size = 512;
    const n = size * size;
    const onCpu: number[] = [];
    onCpu.length = n;
    const cpuStart = Date.now();
    for (let i = 0; i < n; i++) onCpu[i] = pixel(i, size, things, lights, camera);
    const cpuMs = Date.now() - cpuStart;

    const onGpu: number[] = [];
    const times = renderOnGpu(size, things, lights, camera, onGpu);

    let cpuSum: number = 0;
    let gpuSum: number = 0;
    let differ = 0;
    for (let i = 0; i < n; i++) {
        cpuSum += channels(onCpu[i]);
        gpuSum += channels(onGpu[i]);
        if (onCpu[i] != onGpu[i]) differ++;
    }

    print("512x512: cpu " + cpuMs + " ms, gpu " + times[1] + " ms (first launch " + times[0] + " ms)");
    print("checksum cpu " + cpuSum + ", gpu " + gpuSum + ", pixels that differ " + differ);
    writePpm("rtbench_gpu.ppm", size, onGpu);
    print("the GPU's picture: rtbench_gpu.ppm");

    // and a picture large enough to keep the GPU busy
    const large: number[] = [];
    const largeTimes = renderOnGpu(2048, things, lights, camera, large);
    let largeSum: number = 0;
    for (let i = 0; i < large.length; i++) largeSum += channels(large[i]);
    print("2048x2048: gpu " + largeTimes[1] + " ms, checksum " + largeSum);
}
