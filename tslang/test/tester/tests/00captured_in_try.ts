// A variable of a `try` body, a `catch` clause or a `finally` that a closure captures lives in a cell of the heap,
// given back when its scope ends: on every way out, and none made for a clause that does not run (#2667).
// The sanitizer runs of this file count what is left.
function call(f: (x: number) => string): number { let n = 0; for (let i = 0; i < 3; i++) n += f(i).length; return n; }
function bad(x: number): string { if (x == 1) throw 7; return "b"; }

function inBody(): number { try { let c = 0; call(x => { c = x; return "b"; }); return c; } catch (e) { return -1; } }
function bodyThrows(): number { let r = 0; try { let c = 0; call(x => { c = x; return bad(x); }); r = c; } catch (e) { r = -1; } return r; }
function inClause(k: number): number {
    let r = 0;
    try { if (k == 1) throw 5; } catch (e) { let c = 0; call(x => { c += x + 1; return "b"; }); r = c; }
    return r;
}
function textInClause(k: number): number {
    let r = 0;
    try { if (k == 1) throw 5; } catch (e) { let s = "q" + k; call(x => { s = s + x; return "b"; }); r = s.length; }
    return r;
}
function inFinally(k: number): number {
    let r = 0;
    try { try { if (k == 1) throw 5; } finally { let c = 0; call(x => { c += x + 1; return "b"; }); r += c; } } catch (e) { r += 100; }
    return r;
}
function clauseThrows(): number {
    let r = 0;
    try { try { throw 1; } catch (e) { let c = 0; call(x => { c = x; return bad(x); }); r = c; } } catch (e) { r = 50; }
    return r;
}
function loopInBody(k: number): number {
    let r = 0;
    try {
        for (let i = 0; i < 4; i++) {
            if (i == k) continue;
            let c = i;
            call(x => { c += x; return "b"; });
            r += c;
            if (c > 5) break;
        }
    } catch (e) { r = -1; }
    return r;
}
// the ways out written before the variable is declared
function leftEarly(k: number): number {
    let r = 0;
    try {
        for (let i = 0; i < 5; i++) {
            if (i == k) continue;
            if (i == k + 3) break;
            if (k == 4) return r;
            let c = i, s = "s" + i;
            if (c == 2) continue;
            call(x => { c += x; s = s + x; return "b"; });
            r += c + s.length;
        }
        if (k == 2) return r;
        let t = "t" + k;
        call(x => { t += x; return "b"; });
        if (k == 1) throw 1;
        let last = 1;
        call(x => { last += x; return "b"; });
        r += t.length + last;
    } catch (e) { r += 1000; }
    return r;
}
function leftOuter(k: number): number {
    let r = 0;
    outer: for (let j = 0; j < 3; j++) {
        try {
            for (let i = 0; i < 3; i++) { if (i == k) continue outer; if (j == 2) break outer; let c = i; call(x => { c += x; return "b"; }); r += c; }
            let d = j;
            call(x => { d += x; return "b"; });
            r += d;
        } finally { r += 100; }
    }
    return r;
}
function branch(k: number): number {
    try { if (k == 2) { let c = 0; call(x => { c = x; return "b"; }); return c; } else { let d = 1; d++; return d + 10; } } catch (e) { return -1; }
}
function returnBefore(k: number): number {
    try { let c = 0; if (k == 1) return 1; call(x => { c = x; return "b"; }); if (k == 2) return c + 20; c++; return c; } catch (e) { return -1; }
}
function constOfBody(k: number): number { try { const c = k * 2; let n = 0; call(x => { n += c; return "b" + c; }); return n; } catch (e) { return -1; } }
function inCase(k: number): number {
    try {
        switch (k) {
            case 1: { let c = 0; call(x => { c = x + 5; return "b"; }); return c; }
            case 2: let d = 0; call(x => { d = x; return "b"; }); return d;
        }
    } catch (e) { return -1; }
    return 0;
}
function loopAround(): number {
    let r = 0;
    for (let j = 0; j < 3; j++) {
        try { throw 1; }
        catch (e) { let c = j; if (j == 1) continue; call(x => { c += x; return "b"; }); r += c; }
        finally { let g = false; call(x => { g = true; return "b"; }); if (g) r += 10; }
    }
    return r;
}
// ...and of a switch, in no try: the variables of all its cases are made in front of it (#2680)
function switchReturns(k: number): number {
    switch (k) {
        case 1: return 5;
        case 2: let d = 0; call(x => { d = x; return "b"; }); return d;
        case 3: { let h = "h" + k; call(x => { h += x; return h; }); return h.length; }
        case 4: if (k == 4) break; return 9;
        case 5: throw 5;
        case 6: bad(1); return 6;
        case 7: try { return 7; } finally { k++; }
        default: let g = 1; call(x => { g += x; return "c"; }); if (g > 1) break; return g;
    }
    return 0;
}
function switchInLoops(k: number): number {
    let r = 0;
    outer: for (let j = 0; j < 3; j++) {
        for (let m = 0; m < 2; m++) {
            switch (k) {
                case 1: r++; if (m == 0) continue; continue outer;
                case 3: break outer;
                case 2: let d = 0; call(x => { d = x; return "b"; }); r += d;
            }
        }
    }
    return r;
}
function switches(): string {
    let r = "";
    for (let k = 1; k < 9; k++) {
        try { r += switchReturns(k) + ";"; } catch (e) { r += "e;"; }
    }
    for (let k = 1; k < 4; k++) r += switchInLoops(k) + ";";
    return r;
}
function twoOfBody(k: number): number {
    let r = 0;
    try { let c = 0, s = "z" + k; call(x => { c = x; s += "y"; return bad(x); }); r = s.length + c; } catch (e) { r = 9; }
    return r;
}
function outlives(): number {
    const fs: (() => number)[] = [];
    try { for (let i = 0; i < 3; i++) { let c = i; fs.push(() => c++); } } catch (e) { }
    let t = 0;
    for (const f of fs) t += f();
    for (const f of fs) t += f();
    return t;
}
function sameNames(): number {
    let c = 0;
    try { let c = 1; call(x => { c += x; return bad(x); }); } catch (e) { let c = 2; call(x => { c += x; return "b"; }); }
    c++;
    return c;
}

function main() {
    for (let i = 0; i < 20; i++) {
        assert(inBody() == 2, "in the body");
        assert(bodyThrows() == -1, "the body throws");
        assert(inClause(0) == 0 && inClause(1) == 6, "in the clause");
        assert(textInClause(0) == 0 && textInClause(1) == 5, "a text in the clause");
        assert(inFinally(0) == 6 && inFinally(1) == 106, "in the finally");
        assert(clauseThrows() == 50, "the clause throws");
        assert(loopInBody(0) == 15 && loopInBody(3) == 12, "a loop in the body");
        assert(leftEarly(0) == 18, "left early 0");
        assert(leftEarly(1) == 1019, "left early 1");
        assert(leftEarly(2) == 40, "left early 2");
        assert(leftEarly(4) == 0, "left early 4");
        assert(leftOuter(1) == 306, "left outer 1");
        assert(leftOuter(5) == 331, "left outer 5");
        assert(branch(1) == 12 && branch(2) == 2, "a branch");
        assert(returnBefore(1) == 1 && returnBefore(2) == 22 && returnBefore(3) == 3, "a return before");
        assert(constOfBody(3) == 18, "a const");
        assert(inCase(1) == 7 && inCase(2) == 2 && inCase(3) == 0, "a case");
        assert(loopAround() == 38, "a loop around");
        assert(twoOfBody(1) == 9, "two");
        assert(outlives() == 9, "closures that outlive the try");
        assert(sameNames() == 1, "of one name");
    }

    for (let i = 0; i < 5; i++) assert(switches() == "5;2;5;0;e;e;7;0;6;12;0;", "switches");
    print("done.");
}
