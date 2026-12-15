// #1506: a function that takes a value or `undefined` - an optional parameter, or one with a default - given where the
// type's parameter is always given a value
let log = "";

function call(f: (max: number) => void) { f(7.5); }

function callMember(m: { c: (max: number) => void }) { m.c(7.5); }

function constrained<M extends { c: (max: number) => void }>(m: M) { m.c(7.5); }

function constrainedString<M extends { c: (s: string) => void }>(m: M) { m.c("z" + log.length); }

function byDefault(a = 2.5) { log += `${a};`; }

function optional(a?: number) { log += a === undefined ? "none;" : `${a};`; }

// (an optional `number` over integers: a missing one is undefined, not what is past the array's end, #1508)
function restOfInts(f: (...args: int[]) => void) { f(); f(4); f(0); }

function fixedAndRestOfInts(f: (c: number, ...args: int[]) => void) { f(1); f(1, 4); f(1, 4, 5); }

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

    log = "";
    restOfInts(optional);
    assert(log == "none;4;0;", "an optional over a rest of integers");

    log = "";
    restOfInts((a = 2.5) => { log += `${a};`; });
    assert(log == "2.5;4;0;", "a default over a rest of integers");

    log = "";
    fixedAndRestOfInts((c: number, a?: number, b?: number) => {
        log += (a === undefined ? "none," : `${a},`) + (b === undefined ? "none;" : `${b};`);
    });
    assert(log == "none,none;4,none;4,5;", "two optionals past a fixed parameter");

    print("done.");
}
