// map(run) of a `run` that calls an optional interface method once it tested it is there (#2023): `p.init()` is a
// call of the method, its result a string (it was typed `string | undefined`, as `p.init?.()` is), a TypeError where
// there is none; under -mm=own an object literal without the method no longer hid which functions the call may run
interface P { name: string; init?(): string; done?(): void; }

function run(p: P) { return p.init ? p.init() : "no:" + p.name; }
function run2(p: P) { if (p.init) return p.init(); return "none"; }
function each(a: P[], f: (p: P) => string) { const r: string[] = []; for (let i = 0; i < a.length; i++) r[i] = f(a[i]); return r; }

function main() {
    const ps: P[] = [{ name: "c" }, { name: "d", init: () => "arrow d" }];
    assert(ps.map(run).join(",") == "no:c,arrow d", "map(run)");
    assert(each(ps, run).join(",") == "no:c,arrow d", "a function of a string given run");
    assert(ps.map(run2).join(",") == "none,arrow d", "map(run2)");
    assert(ps[0].init?.() == undefined && ps[1].init?.() == "arrow d", "?. still gives undefined");
    ps[0].done?.();
    let thrown = false;
    try { ps[0].done(); } catch (e) { thrown = true; }
    assert(thrown, "a call of a method that is not there throws");
    print("done.");
}
