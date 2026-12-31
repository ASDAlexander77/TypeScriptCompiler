// The keys of an interface with a function (#2892: `Object.keys(o)` threw "the keys of the value ... are not known"), and an `any`
// cast to such an interface (it did not compile when the function must be there, and dropped one that may be missing)
interface MayRun { run?: () => string; b: number }
interface Runs { go: () => string; b: number }
interface HasMethod { b: number; ask(x: number): number; ask2?(): void }

function keysOf(o: MayRun): string { let s = ""; for (const k in o) s += k + " "; return s; }

function main() {
    const none: MayRun = { b: 1 };
    assert(Object.keys(none).join() == "b" && keysOf(none) == "b " && !("run" in none), "one that is missing");
    const some: MayRun = { run: () => "ran", b: 1 };
    assert(Object.keys(some).length == 2 && Object.keys(some).includes("run") && "run" in some, "one that is there");
    assert(JSON.stringify(none) == '{"b":1}', "JSON");
    const spread = { ...none, z: 1 };
    assert(Object.keys(spread).join() == "b,z", "spread");
    const { b, ...rest } = none;
    assert(b == 1 && Object.keys(rest).length == 0, "the rest");

    const runs: Runs = { go: () => "went", b: 2 };
    assert(Object.keys(runs).join() == "go,b", "one that must be there");
    const method: HasMethod = { b: 1, ask(x) { return x + 1; } };
    assert(Object.keys(method).length == 2, "a method");

    // an object literal's function can't be given to the interface: said, not dropped
    const literal = { go: () => "went", b: 3 };
    const held: any = literal;
    let said = "";
    try { const read = <Runs>held; } catch (e) { said = "threw"; }
    assert(said == "threw", "an any cast to it");
    const literal2 = { run: () => "ran", b: 4 };
    const held2: any = literal2;
    said = "";
    try { const read2 = <MayRun>held2; } catch (e) { said = "threw"; }
    assert(said == "threw", "an any cast to one that may be missing");
    const held3: any = runs;
    assert((<Runs>held3).go() == "went", "an any that holds the interface");
    const parsed = <MayRun>JSON.parse('{"b":5}');
    assert(parsed.b == 5 && parsed.run === undefined, "a parsed object");
    print("done.");
}
main();
