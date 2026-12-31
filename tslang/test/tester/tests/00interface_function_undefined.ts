// An interface's optional function given undefined is undefined (#2893: it was read as a function, one that is not there)
interface Runs { run?: () => string; b: number }
class Runner { run?: () => string; b: number = 1; }
function yes(): boolean { return true; }
function missing(r: Runs): boolean { return r.run === undefined; }
function call(r: Runs): string { return r.run?.() ?? "none"; }

function main() {
    const given: Runs = { b: 1, run: undefined };
    assert(given.run === undefined && typeof given.run == "undefined", "given undefined");
    if (given.run) assert(false, "it is true");
    assert(missing(given) && missing({ b: 1 }) && missing({ b: 1, run: undefined }), "given on");
    assert(call(given) == "none" && call({ b: 1, run: () => "ran" }) == "ran", "called");
    const chosen: Runs = { b: 1, run: yes() ? undefined : () => "x" };
    assert(chosen.run === undefined, "chosen: undefined");
    const other: Runs = { b: 1, run: yes() ? () => "x" : undefined };
    assert(other.run !== undefined && other.run!() == "x", "chosen: a function");
    const c = new Runner();
    const empty: Runs = c;
    assert(empty.run === undefined, "a class's, not set");
    let thrown = "";
    try { given.run!(); } catch (e) { thrown = "threw"; }
    assert(thrown == "threw", "called though it is not there");
    print("done.");
}
main();
