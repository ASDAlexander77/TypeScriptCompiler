// A function given as another function type - its result dropped or widened, fewer parameters than the type has - is
// called through an adapter, and is still the same function: `handlers.indexOf(f)` finds it (#2714).
function plain() {}
function five(): number { return 5; }

class Listeners {
    handlers: (() => void)[] = [];
    on(h: () => void) { this.handlers.push(h); }
    off(h: () => void) {
        let kept: (() => void)[] = [];
        for (const x of this.handlers) if (x !== h) kept.push(x);
        this.handlers = kept;
    }
}

class Point {
    x = 3;
    get3(): number { return this.x; }
}

function same(a: () => void, b: () => void) { return a === b; }

function main() {
    // functions of different types in an array
    const list = [plain, five];
    assert(list[0] === plain);
    assert(list[1] !== plain);
    assert(list[1] === five);

    let k = 1;
    const up = () => k++;
    const down = () => k--;
    const text = () => "s" + k;

    const v: () => void = up;
    assert(v === up);
    assert(v !== down);
    const more: (x: number, y: number) => number = five;
    assert(more === five);
    assert(!(more !== five));

    // through one adapter and another
    const wide: () => number | string = up;
    const wide2: () => number | string = up;
    assert(wide === wide2);
    assert(wide === up);
    const again: (n: number) => void = wide;
    assert(again === up);
    assert(again !== down);
    assert(same(up, up) && !same(up, down) && !same(five, plain));

    const both = [up, text];
    assert(both[0] === up);
    assert(both[0] !== both[1]);
    assert(both[1] === text);

    const l = new Listeners();
    l.on(up);
    l.on(five);
    l.on(down);
    l.off(five);
    assert(l.handlers.length == 2);
    l.off(up);
    assert(l.handlers.length == 1);
    assert(l.handlers[0] === down);

    // a closure made anew is another function
    const make = (n: number) => () => n;
    const m1 = make(1);
    const m2 = make(1);
    const d1: () => void = m1;
    assert(d1 === m1);
    assert(d1 !== m2);

    let none: (() => void) | null = null;
    assert(none !== up);
    none = up;
    assert(none === up);

    print("done.");
}
