import { World } from "./own_facts248_base";
import { TrainCore } from "./own_facts249_core";

export class Train {
    private core: TrainCore;
    constructor(world: Shared<World>) {
        this.core = new TrainCore(world);
        this.core.build();
    }
    total(): number {
        return this.core.total();
    }
}
