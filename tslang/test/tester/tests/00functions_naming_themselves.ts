// A function's own name in its body is the closure that runs. It was the variable holding it, captured - a cycle nothing gave
// back under rc (#2826; AddressSanitizer reports it) - or a closure made anew, not equal to the one that runs (#2828). One whose
// type was not written was not known as a value in its own body (#2827), and one called by an arrow in it was "using value
// defined outside the region" (#2829).

type F = () => void;

function each(xs: number[], f: (x: number) => void) {
    for (let i = 0; i < xs.length; i++) f(xs[i]);
}

function text(i: number): string {
    return "a text of its own " + i;
}

// #2826: an arrow that calls itself, holding something of the heap
function arrows(n: number) {
    const mine = [text(n), text(n + 1)];
    let calls = 0;
    const go = (k: number) => { calls += mine.length; if (k > 0) go(k - 1); };
    go(3);
    const viaInner = (k: number): void => { calls++; each([k], x => { if (x > 0) viaInner(x - 1); }); };
    viaInner(2);
    const sum = (k: number): number => k <= 0 ? mine[0].length - mine[0].length : k + sum(k - 1);
    const typed: (k: number) => number = k => k <= 0 ? mine.length : 1 + typed(k - 1);
    return calls * 100 + sum(4) + typed(3);
}

// #2827: named as a value, its type not written
function untyped() {
    let c = 0;
    const later: F[] = [];
    function tick() { c++; if (c < 3) later.push(tick); }
    tick();
    while (later.length > 0) later.pop()!();
    const apply = (f: (n: number) => number, n: number) => f(n);
    function down(n: number) { let r = 0; if (n > 1) r = apply(down, n - 1); return r + 1; }
    const named = function self(n: number) { c++; if (n > 0) each([n - 1], self); };
    named(2);
    return c * 10 + down(4);
}

// #2828: one closure
function same() {
    let c = 0;
    const hs: F[] = [];
    function onTick() { c++; if (c < 3) onTick(); hs.push(onTick); }
    onTick();
    assert(hs.length == 3, "three");
    assert(hs[0] === hs[1] && hs[1] === hs[2], "the same in each call");
    assert(hs[0] === onTick, "and outside");
    function add() { c += 10; }
    const a = add, b = add;
    assert(a === b && a === add, "read twice");
    a(); b(); add();
    const many: F[] = [];
    function inLoop() { c += 100; }
    for (let i = 0; i < 2; i++) many.push(inLoop);
    assert(many[0] === many[1], "read in a loop");
    many[1]();
    const arrow = () => { c++; hs.push(arrow); };
    arrow();
    assert(hs[3] === arrow, "an arrow");
    return c;
}

// #2829: called by a function in it
function inner() {
    let n = 0;
    const seen: string[] = [];
    function visit(k: number): void { n += k; seen.push(text(k)); if (k > 0) each([k - 1], x => visit(x)); }
    visit(3);
    function untypedVisit(k: number) { n += k; if (k > 0) each([k - 1], x => { untypedVisit(x); }); }
    untypedVisit(2);
    return n * 10 + seen.length;
}

// a function used before its place, two that call each other, a parameter of the function's name
function others() {
    let c = 1;
    const early = [f, f];
    function f() { return c++; }
    const first = early[0]() + early[1]();
    function even(k: number): boolean { c++; return k == 0 ? true : odd(k - 1); }
    function odd(k: number): boolean { c++; return k == 0 ? false : even(k - 1); }
    function p(p: number) { c += p; return p; }
    const g = [p, p];
    return (even(4) ? 1000 : 0) + first * 100 + g[0](1) + g[1](2) + c;
}

// in a generic function, each instance its own
function outer<T>(xs: T[], show: (t: T) => string) {
    let out = "";
    const back = (i: number): void => { if (i < 0) return; out += show(xs[i]); back(i - 1); };
    back(xs.length - 1);
    return out;
}

for (let i = 0; i < 20; i++) {
    assert(arrows(i) == 1115, "arrows");
    assert(untyped() == 64, "untyped");
    assert(same() == 134, "same");
    assert(inner() == 94, "inner");
    assert(outer([1, 2], x => "n" + x) == "n2n1" && outer(["a", "b"], x => x + x) == "bbaa", "generic");
}

assert(others() == 1314, "others");
print("done.");
