// `ready && start()` where `start` gives nothing (#2888: it did not compile)
let total = 0;
function add(x: number) { total += x; }
function fail(text: string): never { throw text; }
class Counter { add(x: number) { total += x; } }
function text(there: boolean): string | undefined { return there ? "s" : undefined; }
function count(there: boolean): number | null { return there ? 5 : null; }

function took(want: number, what: string) {
    assert(total == want, what);
    total = 0;
}

function main() {
    const yes = total == 0, no = total == 1;
    const c = new Counter();
    yes && add(1); no && add(2); took(1, "a && f()");
    yes || add(1); no || add(2); took(2, "a || f()");
    yes && c.add(4); took(4, "a && o.m()");
    yes && yes && add(1); yes && no && add(2); took(1, "a && b && f()");
    yes && no || add(3); took(3, "a && b || f()");
    count(true) && add(1); text(true) && add(2); text(false) && add(4); took(3, "of an optional");
    count(true) ?? add(1); count(false) ?? add(2); took(2, "a ?? f()");
    (yes && add(1)); void (yes && add(2)); took(3, "in parentheses, void");
    const callback: ((x: number) => void) | undefined = add; callback && callback(3); took(3, "a callback that may be missing");
    for (let i = 0; i < 3; i++) i > 0 && add(i); took(3, "a loop's body");
    for (let i = 0; i < 3; i > 0 && add(i), i++) { } took(3, "a loop's step");
    const later = () => yes && add(1); later(); took(1, "an arrow's value");
    if (yes && add(1)) assert(false, "nothing is false"); took(1, "an if's condition");
    const r = yes && add(1); assert(r === undefined, "kept"); took(1, "kept");
    const s = no && add(1); assert(s === false, "kept, not called"); took(0, "kept, not called");
    const l = text(true) || fail("none"); assert(l.length == 1, "|| never");
    const n = count(true) ?? fail("none"); assert(n + 1 == 6, "?? never");
    let caught = "";
    try { text(false) || fail("none"); } catch (e) { caught = "none"; }
    assert(caught == "none", "|| never, thrown");
    print("done.");
}
main();
