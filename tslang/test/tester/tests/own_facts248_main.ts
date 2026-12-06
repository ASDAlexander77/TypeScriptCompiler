// TSLANG 248: the constructor of a class here whose base another module defines keeps a parameter: no other
// module calls it (it fills no slot of the base's vtable), so it may
import { RideBase } from "./own_facts248_base";

class Opts {
    v = 1.0;
}

@final
class Derived extends RideBase {
    private o: Opts;
    constructor(o: Opts) {
        super();
        this.o = o;
    }
    get(): number {
        return this.o.v + this.world.value.n;
    }
}

function main() {
    const d = new Derived(new Opts());
    print(d.get());
}
