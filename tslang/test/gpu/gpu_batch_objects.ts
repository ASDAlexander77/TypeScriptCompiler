// Class objects inside gpuBatch (docs/gpu.md): each is copied to the GPU at its first launch and stays there, the
// next launches (in an array of them, in another array, or alone) work on the same copy, and the fields come back
// into the objects when the batch ends. An array of them the CPU changes in the batch is seen as changed. Needs a
// GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on these). It
// prints:
//
//   batch objects: ok
//
//   tslang --emit=exe gpu_batch_objects.ts -o gpu_batch_objects.exe     (or tslang --emit=jit gpu_batch_objects.ts)

class Body {
    x: number = 0;
    v: number;
    steps: int = 0;

    constructor(v: number) {
        this.v = v;
    }

    step(dt: number) {
        this.x = this.x + this.v * dt;
        this.steps = this.steps + 1;
    }
}

class Heavy extends Body {
    mass: number = 2;

    step(dt: number) {
        this.x = this.x + this.v * dt / this.mass;
        this.steps = this.steps + 1;
    }
}

class World {
    dt: number = 0.5;
    ticks: int = 0;
}

@kernel
function move(i: int, bodies: Body[], world: World) {
    bodies[i].step(world.dt);
    if (i == 0) {
        world.ticks = world.ticks + 1;
    }
}

function make(n: int): Body[] {
    const bodies: Body[] = [];
    for (let i = 0; i < n; i++) {
        bodies.push(i % 3 == 0 ? new Heavy(i) : new Body(i));
    }

    return bodies;
}

// the launches, on the GPU in a batch or on the CPU: the first half of the bodies, then all of them (the first
// half's objects are the same copies), then the half with its first body changed for the last one
function run(bodies: Body[], world: World, launch: (bodies: Body[], world: World) => void) {
    const half: Body[] = bodies.slice(0, bodies.length / 2);
    for (let s = 0; s < 10; s++) {
        launch(half, world);
    }

    for (let s = 0; s < 10; s++) {
        launch(bodies, world);
    }

    // the CPU changes the array (not the objects): the launch sees the change
    half[0] = bodies[bodies.length - 1];
    launch(half, world);
}

function main() {
    const n = 1000;
    const gpu = make(n);
    const cpu = make(n);
    const gpuWorld = new World();
    const cpuWorld = new World();

    gpuBatch(() => {
        run(gpu, gpuWorld, (bodies: Body[], world: World) => {
            gpuLaunch(move, bodies.length, bodies, world);
        });
    });
    run(cpu, cpuWorld, (bodies: Body[], world: World) => {
        for (let i = 0; i < bodies.length; i++) {
            move(i, bodies, world);
        }
    });

    let wrong = 0;
    for (let i = 0; i < n; i++) {
        if (gpu[i].x != cpu[i].x || gpu[i].steps != cpu[i].steps) {
            if (wrong < 5) {
                print("body", i, "gpu", gpu[i].x, gpu[i].steps, "cpu", cpu[i].x, cpu[i].steps);
            }
            wrong++;
        }
    }

    // thread 0 ticks once a launch: 21
    if (gpuWorld.ticks != 21 || cpuWorld.ticks != 21) {
        print("ticks", gpuWorld.ticks, cpuWorld.ticks);
        wrong++;
    }

    // the last body was in the last launch: 11 steps, the first 20
    if (gpu[n - 1].steps != 11 || gpu[0].steps != 20) {
        print("steps", gpu[0].steps, gpu[n - 1].steps);
        wrong++;
    }

    print(wrong == 0 ? "batch objects: ok" : "batch objects: wrong");
}
