// #1506: a callback's parameter typed only by its default takes its type from where the callback is given: the
// constraint of a generic's type parameter, or a union of literals
let log = "";

function member<M extends { c: (max: number) => void }>(m: M) { m.c(7.5); }

function memberReturned<M extends { c: (max: number) => void }>(m: M): M { m.c(7.5); return m; }

function whole<M extends (max: number) => void>(m: M) { m(7.5); }

function text<M extends { c: (s: string) => void }>(m: M) { m.c("z" + log.length); }

class Runner {
    run<M extends { c: (max: number) => void }>(m: M) { m.c(2.5); }
}

function literals(f: (max: 1 | 2) => void) { f(2); }

function restOfLiterals(f: (...args: (1 | 2)[]) => void) { f(); f(2); }

function names(f: (s: "a" | "b") => void) { f("b"); }

function main() {
    // (7.5 keeps its fraction: an integer default does not make the parameter an integer)
    member({ c: (max = 3) => { log += `${max};`; } });
    member({ c(max = 3) { log += `${max};`; } });
    member({ c: function (max = 3) { log += `${max};`; } });
    whole((max = 3) => { log += `${max};`; });
    assert(log == "7.5;7.5;7.5;7.5;", "typed by the constraint");

    log = "";
    member({ c: (max = 3) => { log += `${max};`; }, extra: "x" });
    new Runner().run({ c: (max = 3) => { log += `${max};`; } });
    assert(log == "7.5;2.5;", "a field the constraint does not name, a method");

    log = "";
    // (one call each: -mm=own refuses a returned borrow used after a call that may release it)
    const o = memberReturned({ c: (max = 3) => { log += `${max};`; }, extra: "x" });
    assert(o.extra == "x", "the argument's own type is returned");
    o.c();
    const p = memberReturned({ c: (max = 3) => { log += `${max};`; } });
    p.c(1.5);
    assert(log == "7.5;3;7.5;1.5;", "a returned member, with and without its argument");

    log = "";
    let base = 1;
    member({ c: (max = 3) => { log += `${max + base};`; } });
    assert(log == "8.5;", "a captured local");

    log = "";
    text({ c: (s = "a") => { log = s; } });
    assert(log == "z0", "a string");

    log = "";
    literals((max = 3) => { log += `${max};`; });
    restOfLiterals((max = 3) => { log += `${max};`; });
    restOfLiterals((max?: number) => { log += max === undefined ? "none;" : `${max};`; });
    names((s = "zz") => { log += s; });
    assert(log == "2;3;2;none;2;b", "unions of literals");

    print("done.");
}
