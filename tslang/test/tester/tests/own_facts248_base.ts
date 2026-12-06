// TSLANG 248/249: a base class another module imports, holding a readonly Shared<World>
export class World {
    n = 2.0;
    private xs: number[] = [];
    sOfZ(z: number): number {
        if (this.xs.length < 4) {
            this.xs.push(z);
        }
        return z * 0.5;
    }
}

export class RideBase {
    readonly world: Shared<World> = new Shared(new World());
    trainZ = 2.0;
    front(): number {
        return this.world.value.sOfZ(this.trainZ);
    }
}
