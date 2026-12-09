// A catch variable read by a closure of its clause. Without ownership tracking the handler filled the variable itself,
// which a closure's capture had made a cell of the heap: the closure read something else ("Can't cast from any type").
// Under rc and own the cell was released where the clause ends and again by the cleanup of a `try` around it (a crash
// on wasm).
class Failure {
    constructor(public code: number, public text: string) {}
}

function failsSync(code: number): number { throw new Failure(code, "f" + code); }

function inFunction(code: number): number {
    let n = 0;
    try { failsSync(code); } catch (x) { const read = () => (<Failure>x).code; n = read(); }
    return n;
}

function inNestedTry(code: number): number {
    let n = 0;
    try {
        try { failsSync(code); } catch (x) { const read = () => (<Failure>x).code; n = read(); }
        failsSync(code + 1);
    } catch (y) {
        n = n * 10 + (<Failure>y).code;
    }

    return n;
}

function withFinally(code: number): string {
    let text = "";
    try { failsSync(code); } catch (x) { const read = () => (<Failure>x).text; text = read(); } finally { text += "."; }
    return text;
}

function textOf(code: number): string {
    let text = "";
    try { throw "s" + code; } catch (x) { const read = () => <string>x + "!"; text = read(); }
    return text;
}

function main() {
    assert(inFunction(7) == 7, "read by an arrow");
    assert(inNestedTry(3) == 34, "read by an arrow, in a try inside a try");
    assert(withFinally(5) == "f5.", "read by an arrow, with a finally");
    assert(textOf(2) == "s2!", "a string read by an arrow");

    let sum = 0;
    for (let i = 1; i <= 4; i++) {
        sum += inFunction(i);
    }
    assert(sum == 10, "read by an arrow, in a loop");

    print("done.");
}
