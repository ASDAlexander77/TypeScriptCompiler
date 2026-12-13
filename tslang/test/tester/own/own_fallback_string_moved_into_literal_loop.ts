// -mm=own --own-fallback=count: a string `let` (or a kept string parameter) moved into an object literal's field and
// used again after it, or given to two of its fields, is counted as rc counts it: plain own refuses it (it neither
// copies the string there nor gives it a second owner), so the flag leaves it to rc's counts, as it does an object.
// Each string is read after churn() has reused anything freed too early.
interface P {
    k: string;
}

function churn() {
    const junk: string[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push("junk" + i);
    }
}

// read again after the move
function usedAfter(i: number) {
    let s = "s" + i;
    const o = { s, n: i };
    churn();
    return s.length + o.s.length;
}

// given to two fields
function twice(i: number) {
    let s = "t" + i;
    const o = { a: s, b: s };
    churn();
    return o.a.length + o.b.length;
}

// a kept parameter taken by the literal, read after
function kept(k: string): P {
    const r: P = { k };
    churn();
    if (k.length == 0) print("bad");
    return r;
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        total += usedAfter(i) + twice(i) + kept("k" + i).k.length;
    }

    print(total);
}
