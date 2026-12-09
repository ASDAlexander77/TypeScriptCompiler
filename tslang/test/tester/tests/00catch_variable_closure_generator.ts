// A catch variable read by a closure of its clause, in a generator (00catch_variable_closure.ts for a function).
// The default memory model only: -mm=own refuses a generator's variable that a closure captures, and under -mm=rc a
// closure over a block's local in a generator frees it wrongly when the generator goes (with no `try` at all).
class Failure {
    constructor(public code: number, public text: string) {}
}

function failsSync(code: number): number { throw new Failure(code, "f" + code); }

function* inGenerator(code: number) {
    let n = 0;
    try { failsSync(code); } catch (x) { const read = () => (<Failure>x).code; n = read(); }
    yield n;
}

function* inGeneratorNestedTry(code: number) {
    let n = 0;
    try {
        try { failsSync(code); } catch (x) { const read = () => (<Failure>x).code; n = read(); }
        yield n;
        failsSync(code + 1);
        yield -1;
    } catch (y) {
        n = (<Failure>y).code;
    }

    yield n;
}

function* afterYield(code: number) {
    let n = 0;
    try { yield 1; failsSync(code); yield 2; } catch (x) { const read = () => (<Failure>x).code; const text = "a" + code; n = read() + text.length; }
    yield n;
}

function main() {
    let seen = "";
    for (const v of inGenerator(6)) seen += v;
    assert(seen == "6", "read by an arrow in a generator");

    seen = "";
    for (const v of inGeneratorNestedTry(3)) seen += v;
    assert(seen == "34", "read by an arrow in a generator, in a try inside a try");

    seen = "";
    for (const v of inGeneratorNestedTry(3)) seen += v;
    for (const v of afterYield(7)) seen += v;
    assert(seen == "3419", "read by an arrow in a generator, thrown after a yield");

    print("done.");
}
