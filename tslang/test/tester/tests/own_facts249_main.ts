// TSLANG 249: an inherited readonly field (`this.world`, of the imported RideBase) lent to a constructor of another
// module that may drop things. The field is stable in an App, whose class no other module can extend, even
// though another module may extend RideBase and redeclare the field writable.
import { RideBase } from "./own_facts248_base";
import { Train } from "./own_facts249_train";

@final
class App extends RideBase {
    private a: Train;
    private b: Train;
    constructor() {
        super();
        this.a = new Train(this.world);
        this.b = new Train(this.world);
    }
    total(): number {
        return this.a.total() + this.b.total();
    }
}

function main() {
    print(new App().total());
}
