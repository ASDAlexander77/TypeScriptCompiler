// #2603: Prof.init, of another module, overwrites a field of a Prof: the borrow of a Sample's `device` stays
import { Dev, Prof } from "./own_facts2603_prof";
class Sample {
    private device: Dev | null = null;
    private prof: Prof = new Prof();
    initialize(): int {
        const device = new Dev(2);
        this.device = device;
        this.prof.init(device);
        this.prof.init(device);
        return device.handle + 1;
    }
}
function main() { const s = new Sample(); print(s.initialize()); }
main();
