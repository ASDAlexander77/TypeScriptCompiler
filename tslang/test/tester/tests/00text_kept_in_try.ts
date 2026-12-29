// A const that keeps the text a `let` had, the `let` then given another: the same inside a `try` as outside one. Under
// -mm=own it was refused there ("'before' borrows 'kept' but is used here after 'kept' is released or overwritten"),
// and on Linux wherever a typed catch follows in the block (#2669)
function add(s: string, x: string): string { return s + x; }

function inBody(k: number): string {
    try { let kept = "b" + k; const before = kept; for (let i = 0; i < 5; i++) kept = kept + "z"; return before + kept.length; } catch (e) { return ""; }
}
function throughCall(k: number): string {
    let r = "";
    try { let kept = add("b", "" + k); let before = kept; for (let i = 0; i < 5; i++) kept = add(kept, "z"); before += "!"; r = before + kept; } catch (e) { }
    return r;
}
function inClause(k: number): string {
    let r = "";
    try { throw 1; } catch (e) { let kept = "b" + k; const before = kept; while (kept.length < 9) kept += "z"; r = before + kept.length; }
    return r;
}
function inFinally(k: number): string {
    let r = "";
    try { r = "a"; } finally { let kept = "b" + k; const before = kept; while (kept.length < 9) kept += "z"; r = r + before + kept.length; }
    return r;
}
function thrownPast(k: number): number {
    try { let kept = "b" + k; const before = kept; for (let i = 0; i < 5; i++) { kept = kept + "z"; if (i == 3) throw before.length + kept.length; } return 0; } catch (e: number) { return e; }
}
function beforeTypedCatch(k: number): string {
    let kept = "b" + k;
    const before = kept;
    for (let i = 0; i < 5; i++) kept = add(kept, "z");
    let n = 0;
    try { throw 4; } catch (e: number) { n = e; }
    return before + kept.length + n;
}

function main() {
    for (let i = 0; i < 20; i++) {
        assert(inBody(1) == "b17", "in the body");
        assert(throughCall(1) == "b1!b1zzzzz", "through a call");
        assert(inClause(1) == "b19", "in the clause");
        assert(inFinally(1) == "ab19", "in the finally");
        assert(thrownPast(1) == 8, "thrown past");
        assert(beforeTypedCatch(1) == "b174", "before a typed catch");
    }

    print("done.");
}
