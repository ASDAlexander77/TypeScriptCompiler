// A spread is copied where it is evaluated: what an element behind it does to the array comes after (#2604)
function text(r: number[]) { let s = r.length + ":"; for (const v of r) s += " " + v; return s; }
function add(a: number[]): number { a.push(9); return 0; }
function other(a: number[]): number[] { a[0] = 7; return [5]; }
function rest(...r: number[]) { return text(r); }
function restBehind(x: number, ...r: number[]) { return x + "/" + text(r); }
function fail(i: number): number { if (i > 0) throw "no"; return i; }

function calls() {
    let a = [1, 2, 3];
    assert(text([...a, a.push(4), ...a]) == "8: 1 2 3 4 1 2 3 4", "push");
    a = [1, 2, 3];
    assert(text([...a, add(a)]) == "4: 1 2 3 0", "call");
    a = [1, 2, 3];
    assert(text([...a, ...other(a)]) == "4: 1 2 3 5", "spread of a call");
    a = [1, 2, 3];
    assert(text([...a, ...[a.push(4)], ...a, a.push(5)]) == "9: 1 2 3 4 1 2 3 4 5", "many");
    a = [1, 2, 3];
    assert(text([0, ...a, a.pop() as number, ...a]) == "7: 0 1 2 3 3 1 2", "pop");
}

function assignments() {
    let a = [1, 2, 3];
    assert(text([...a, a[0] = 8]) == "4: 1 2 3 8", "assignment");
    let i = 5;
    assert(text([i, ...a, i++, i]) == "6: 5 8 2 3 5 6", "increment");
}

function restArguments() {
    let a = [1, 2, 3];
    assert(rest(...a, a.push(4)) == "4: 1 2 3 4", "rest");
    a = [1, 2, 3];
    assert(restBehind(0, ...a, a.push(4)) == "0/4: 1 2 3 4", "rest behind a parameter");
    a = [1, 2, 3];
    const b: number[] = [];
    b.push(...a, a.push(4));
    assert(text(b) == "4: 1 2 3 4", "push of a spread");
}

function strings() {
    const names = ["a" + 1, "b" + 2];
    const both = [...names, "n" + names.push("c" + 3), ...names];
    assert(both.length == 6, "strings");
    assert(both[1] == "b2" && both[2] == "n3" && both[5] == "c3", "strings kept");
}

function thrown() {
    const a = [1, 2, 3];
    let caught = 0;
    for (let i = 0; i < 3; i++) {
        try {
            caught += [...a, fail(i), ...a].length;
        } catch (e) {
            caught += 100;
        }
    }

    assert(caught == 207, "thrown behind a spread");
}

function main() {
    calls();
    assignments();
    restArguments();
    strings();
    thrown();
    print("done.");
}
