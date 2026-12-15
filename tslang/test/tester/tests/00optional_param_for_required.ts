// #1506: a function that takes a value or `undefined` - an optional parameter, or one with a default - given where the
// type's parameter is always given a value
let log = "";

function call(f: (max: number) => void) { f(7.5); }

function callMember(m: { c: (max: number) => void }) { m.c(7.5); }

function constrained<M extends { c: (max: number) => void }>(m: M) { m.c(7.5); }

function constrainedString<M extends { c: (s: string) => void }>(m: M) { m.c("z" + log.length); }

function byDefault(a = 2.5) { log += `${a};`; }

function optional(a?: number) { log += a === undefined ? "none;" : `${a};`; }

function main() {
    call(byDefault);
    call(optional);
    call((max = 3) => { log += `${max};`; });
    assert(log == "7.5;7.5;7.5;", "functions and an arrow");

    log = "";
    callMember({ c: (max = 3) => { log += `${max};`; } });
    constrained({ c: (max: number = 3) => { log += `${max};`; } });
    assert(log == "7.5;7.5;", "a member, a constraint's member");

    constrainedString({ c: (s = "a") => { log = s; } });
    assert(log == "z8", "a string default");

    let sum: number = 0;
    const f: (n: number) => void = (n = 1) => { sum += n; };
    f(1.5);
    f(2);
    assert(sum == 3.5, "a closure in a variable");

    print("done.");
}
