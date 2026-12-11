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
    print("done.");
}
