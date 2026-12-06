import { World } from "./own_facts248_base";

export class TrainCore {
    private world: Shared<World>;
    private parts: number[] = [];
    constructor(world: Shared<World>) {
        this.world = world;
    }
    build() {
        this.parts = [];
        this.parts.push(this.world.value.sOfZ(3.0));
    }
    total(): number {
        return this.parts.length > 0 ? this.parts[0] : 0.0;
    }
}
