// -mm=own --own-fallback=count: `job.step(this.world)` lends a private field nothing writes after construction (a stable
// field) to a call whose callee keeps the handle it is given (`new Sampler(world)`). The call's captured argument made
// `this` a root a closure captures, and with the flag any call was taken to free everything under such a root - the
// field too: "a value that borrows 'this.world' is used here after it may be released or overwritten" at the call,
// which plain own accepts (#2005, golden_line's watercore and portal). A stable field of a root the caller holds is
// freed by no call. Run under both.
class World {
    n = 1;
}

class Sampler {
    constructor(private world: Shared<World>) {}

    get n(): number {
        return this.world.value.n;
    }
}

class Job {
    private sampler: Sampler | null = null;

    step(world: Shared<World>): boolean {
        this.sampler = new Sampler(world);
        return world.value.n > 0;
    }

    get seen(): number {
        const sampler = this.sampler;
        return sampler ? sampler.n : -1;
    }
}

class Core {
    constructor(private world: Shared<World>) {}

    run(job: Job): boolean {
        const done = job.step(this.world);
        return done;
    }

    grow() {
        this.world.value.n++;
    }
}

function main() {
    const core = new Core(new Shared(new World()));
    const job = new Job();
    assert(core.run(job));
    core.grow();
    assert(job.seen == 2);
    print("done.");
}
