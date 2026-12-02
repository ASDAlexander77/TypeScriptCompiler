// class objects as kernel arguments (docs/gpu.md): an array of them is GpuRuntime.c's GPU_OBJECTS (0x100000) and
// one object GPU_OBJECT (0x200000), each with its fields' bytes, its vtable's pointer first: Particle's 8 + Body's
// mass 8 + pos 16 + v 8 + hits 4 + alive 1, padded to 48; Stats' 8 + 8. Neither is marked only read (0x10000).
class Body {
    mass: number = 1;
}

class Particle extends Body {
    pos: [number, number] = [0, 0];
    v: number = 0;
    hits: int = 0;
    alive: boolean = true;
    step(dt: number) {
        this.pos[0] = this.pos[0] + this.v * dt * this.mass;
        this.hits = this.hits + 1;
    }
}

class Stats {
    total: number = 0;
}

@kernel
function move(i: int, ps: Particle[], dt: number, s: Stats) {
    ps[i].step(dt);
}

function main() {
    const ps: Particle[] = [new Particle()];
    gpuLaunch(move, 1, ps, 0.5, new Stats());
}
