// TSLANG 259: under -mm=own, `this.front.load()` of an imported `Front` ended the borrow `device` of `this.device`. The
// JIT cache compiles the imported module beside this file, generated from its source, which tells ownership inference
// nothing of what `load` destroys; this file is compiled again once the module's object - and its facts - are there
// (jit-cache-own-facts.cmake, from an empty cache).
import { Front } from "./own_facts_front";

class Device {
    n = 3.0;
}

@final
class App {
    private device: Device | null = null;
    private front = new Front();
    init(): number {
        this.device = new Device();
        const device = this.device;
        if (!device) {
            return 0.0;
        }
        this.front.load();
        return device.n + this.front.count();
    }
}

function main() {
    print(new App().init());
}
