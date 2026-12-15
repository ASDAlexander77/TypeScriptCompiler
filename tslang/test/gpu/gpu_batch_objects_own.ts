// gpu_batch_objects.ts under -mm=own (docs/gpu.md's own section): class objects inside gpuBatch, each copied to the
// GPU at its first launch and kept there, the next launches working on the same copy, the fields back in the objects
// when the batch ends. gc's program puts the same objects in a second array (a slice), which own cannot do (an object
// has one owner); here the CPU changes the array in the batch by exchanging two of its elements, and a launch over
// half the threads reaches the first half. It prints:
//
//   batch objects: ok
//
//   tslang --emit=exe -mm=own gpu_batch_objects_own.ts -o gpu_batch_objects_own.exe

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
// half's objects are the same copies), then the first half again with its first body exchanged for the last one
function run(bodies: Body[], world: World, launch: (bodies: Body[], world: World, count: int) => void) {
    const half: int = bodies.length / 2;
    for (let s = 0; s < 10; s++) {
        launch(bodies, world, half);
    }

    for (let s = 0; s < 10; s++) {
        launch(bodies, world, bodies.length);
    }

    // the CPU changes the array (not the objects): the launch sees the change
    const last = bodies.length - 1;
    [bodies[0], bodies[last]] = [bodies[last], bodies[0]];
    launch(bodies, world, half);
}

function main() {
    const n = 1000;
    const gpu = make(n);
    const cpu = make(n);
    const gpuWorld = new World();
    const cpuWorld = new World();

    gpuBatch(() => {
        run(gpu, gpuWorld, (bodies: Body[], world: World, count: int) => {
            gpuLaunch(move, count, bodies, world);
        });
    });
    run(cpu, cpuWorld, (bodies: Body[], world: World, count: int) => {
        for (let i = 0; i < count; i++) {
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

    // the last body, now first, was in the last launch: 11 steps; the first, now last, 20
    if (gpu[0].steps != 11 || gpu[n - 1].steps != 20) {
        print("steps", gpu[0].steps, gpu[n - 1].steps);
        wrong++;
    }

    print(wrong == 0 ? "batch objects: ok" : "batch objects: wrong");
}
