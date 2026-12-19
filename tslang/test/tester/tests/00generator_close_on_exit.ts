// A generator with a try statement and no type written has return() and throw(), which resume it so its finally
// blocks run (#1874), and a for...of left early - by break, return, `continue outer` or a throw - calls return() (#1875)
let log = "";

function* gen() {
    let i = 0;
    try {
        while (true) {
            yield i++;
        }
    } finally {
        log += "c" + i;
    }
}

function first(): number {
    for (const v of gen()) {
        return v;
    }

    return -1;
}

function main() {
    for (const v of gen()) {
        if (v == 2) break;
    }
    assert(log == "c3", "break: " + log);

    log = "";
    assert(first() == 0 && log == "c1", "return: " + log);

    log = "";
    outer: for (let k = 0; k < 2; k++) {
        for (const v of gen()) {
            if (v == 1) continue outer;
        }
    }
    assert(log == "c2c2", "continue outer: " + log);

    log = "";
    try {
        for (const v of gen()) {
            if (v == 0) throw "stop";
        }
    } catch (e) {
        log += e;
    }
    assert(log == "c1stop", "throw: " + log);

    // return() itself
    log = "";
    const g = gen();
    assert(g.next().value == 0);
    assert(g.return(9).done);
    assert(log == "c1", "return(): " + log);
    assert(g.next().done);

    // a loop that runs to the end calls no return()
    log = "";
    function* two() { try { yield 1; yield 2; } finally { log += "f"; } }
    let sum: number = 0;
    for (const v of two()) sum += v;
    assert(sum == 3 && log == "f", "to the end: " + log);

    print("done.");
}
