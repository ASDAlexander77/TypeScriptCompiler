import { Base } from './base';
import { Mid, NumBox, Sub } from './shapes';
import { readAny, readBox, readTyped, write } from './reader';

// A module that reads an object by key sees the keys of its class, whichever module that is in (#2624)
class Own extends Sub {
    public c = "c";
}

class Part<T> extends Base {
    constructor(public p: T) {
        super();
    }
}

// extends nothing any module reads by name
class Apart {
    public z = 1;
}

let failed = 0;
function check(what: string, got: string, expected: string) {
    if (got != expected) {
        print("FAIL", what, "got", got, "expected", expected);
        failed++;
    }
}

function both(what: string, e: Base, k: string, expected: string) {
    check(what + " any", readAny(e, k), expected);
    check(what + " typed", readTyped(e, k), expected);
}

function main() {
    both("own", new Own(), "c", "true c");
    both("own's base's", new Own(), "b", "true 2");
    both("own's first base's", new Own(), "a", "true 1");
    both("own has none", new Own(), "nothing", "false undefined");
    both("another module's", new Sub(), "b", "true 2");
    both("another module's getter", new Sub(), "twice", "true 4");
    both("the middle one", new Mid(), "m", "true 3");
    both("the middle one has none", new Mid(), "b", "false undefined");
    both("a generic class", new Part<number>(7), "p", "true 7");
    both("the base", new Base(), "a", "true 1");
    both("the base has none", new Base(), "b", "false undefined");

    check("of a generic base", readBox(new NumBox(4), "unit"), "true cm");
    check("the generic base's", readBox(new NumBox(4), "v"), "true 4");

    // boxed here as itself, the same keys
    const boxed: any = new Mid();
    const m = "m";
    check("boxed here", `${boxed[m]}`, "3");

    const own = new Own();
    write(own, "b", 5);
    check("written", `${own.b}`, "5");

    check("apart", `${new Apart().z}`, "1");
    if (failed == 0) print("done.");
    else print("FAILED", failed);
}
