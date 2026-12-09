// A catch variable read by a closure of its clause, in a generator (00catch_variable_closure.ts for a function).
// A generator's variable is a field of the generator object, and what reads it from a closure, an object literal's
// method or a generator made in the generator holds the field's address, which it borrows. Under -mm=rc that address
// was released as a cell of the heap (a bad free on wasm32); under -mm=own it was a compile error, and is accepted
// now for a value that stays in its generator (own_err_generator_closure_*.ts for the ones that leave).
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

function* blockLocal(code: number) {
    let n = 0;
    {
        let text = "a" + code;
        const read = () => text.length;
        n = read();
    }

    yield n;
}

function* functionLocal(code: number) {
    let count: number = 1;
    let text = "abc" + code;
    const read = () => text.length + count;
    yield read();
    text = text + "!";
    count = 10;
    yield read();
}

// a closure in a closure, both reading the generator's variable
function* nested(code: number) {
    let text = "n" + code;
    const outer = () => { const inner = () => text.length; return inner() + 1; };
    yield outer();
    text = text + "..";
    yield outer();
}

// an object literal's method reading the generator's variable
function* objectMethod(code: number) {
    let text = "abc" + code;
    const o = { size() { return text.length; } };
    yield o.size();
    text = text + "!";
    yield o.size();
}

// a generator made in the generator, reading its variable
function* innerGenerator(code: number) {
    let text = "abc" + code;
    function* inner() { yield text.length; yield text.length + 1; }
    for (const v of inner()) yield v;
    text = text + "!";
    for (const v of inner()) yield v;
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

    seen = "";
    for (const v of blockLocal(6)) seen += v;
    assert(seen == "2", "a block's local read by an arrow in a generator");

    seen = "";
    for (const v of functionLocal(6)) seen += v;
    assert(seen == "515", "a generator's local read by an arrow, and written between its calls");

    seen = "";
    for (const v of nested(7)) seen += v;
    assert(seen == "35", "a generator's local read by an arrow in an arrow");

    seen = "";
    for (const v of objectMethod(7)) seen += v;
    assert(seen == "45", "a generator's local read by an object literal's method");

    seen = "";
    for (const v of innerGenerator(7)) seen += v;
    assert(seen == "4556", "a generator's local read by a generator made in it");

    print("done.");
}
