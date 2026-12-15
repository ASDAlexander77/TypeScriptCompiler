// Found by the tsc compiler-tests sweep of 2026-12-15 (#1500, #1502).

// #1500: an expression-bodied arrow whose value never comes: as `{ return rej("e"); }`
function rej(r: string): never { throw r; }

// #1502: a function with an optional parameter, or one with a default, given where a rest parameter is expected
let log = "";

function calls(f: (ctx: number, ...args: number[]) => void) {
    f(1);
    f(1, 5);
    f(1, 2.5, 7);
}

function names(f: (...args: string[]) => void) {
    f();
    f("a" + log.length);
}

function main() {
    const t = () => rej("e");
    let caught = 0;
    try { t(); } catch (e) { caught++; }
    const v = (): void => undefined;
    v();
    assert(caught == 1, "never-valued arrow");

    log = "";
    calls((ctx, max = 3) => { log += `${max};`; });
    print(log);
    assert(log == "3;5;2.5;", "default over rest");

    let missing = 0;
    let sum: number = 0;
    calls((ctx, max?: number) => { if (max === undefined) missing++; else sum += max; });
    assert(missing == 1 && sum == 7.5, "optional over rest");

    // a closure, and more parameters than one
    let base = 100;
    let total: number = 0;
    calls((ctx, a = 1, b = 2) => { total += base + a + b; });
    assert(total == 300 + 3 + 7 + 9.5, "two defaults over rest");

    let seen = "";
    names((s = "none") => { seen += s + ";"; });
    assert(seen == "none;a8;", "string default over rest");

    print("done.");
}
