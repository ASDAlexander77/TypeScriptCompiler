// -mm=own: a `let` holding a function, captured by a closure and given another function afterwards
// (#1200). A non-capturing arrow or a named function owns nothing, but the `let`'s declaration
// retain was kept only where the slot was not a closure's cell, so the captured `let` was "takes a
// second reference". The closure must see the last function stored. The same program under every model.
function ten() {
    return 10;
}

function eleven() {
    return 11;
}

function call(h: () => string) {
    return h();
}

// the closure escapes; the captured `let` is never given another value
function make() {
    let g = () => 10;
    return () => g();
}

class Holder {
    fn: () => number = () => 0;
}

function main() {
    // the issue's shape: an arrow, captured, then replaced
    let g = () => 10;
    const f = () => g();
    g = () => 11;
    assert(f() == 11, "arrow replaced");

    // declared with a type, captured, never replaced
    let g2: () => number = () => 10;
    const f2 = () => g2();
    assert(f2() == 10, "typed arrow");

    // a named function, captured, then replaced by another
    let g3 = ten;
    const f3 = () => g3();
    g3 = eleven;
    assert(f3() == 11, "named function replaced");

    // replaced by a closure that owns a string, called through a function, in a loop
    let total = 0;
    for (let i = 0; i < 3000; i++) {
        const k = "a" + i;
        let g4 = () => "s";
        const f4 = () => g4();
        g4 = () => k;
        const r = call(f4);
        total += r.length;
        if (i == 2999) {
            assert(r == "a2999" && f4() == "a2999", "closure replaced");
        }
    }

    assert(total == 13890, "total");

    // a closure gives the captured `let` a closure that owns a string
    let written = 0;
    for (let i = 0; i < 3000; i++) {
        const k = "k" + i;
        let g5 = () => "z";
        const set = () => {
            g5 = () => k;
        };
        set();
        written += g5().length;
    }

    assert(written == 13890, "written by a closure");

    // returned, stored in a field and in an array, called after the function returned
    let made = 0;
    const h = new Holder();
    const kept: (() => number)[] = [];
    for (let i = 0; i < 3000; i++) {
        const f5 = make();
        made += f5();
        h.fn = make();
        made += h.fn();
        if (kept.length < 4) {
            kept.push(make());
        }
    }

    for (const k of kept) {
        made += k();
    }

    assert(made == 60040, "made");
    print("done.");
}
