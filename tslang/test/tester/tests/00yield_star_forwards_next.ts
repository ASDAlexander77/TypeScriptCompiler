// A generator delegating with yield* hands what its next(value) is given on to the delegate's next() (#1953): its
// next() took no value, "Expected 0 arguments, but got 1". Also when the yield*'s value - the delegate's return - is
// used. (Not under -mm=own.)
let got = "";

function* inner() {
    const x: string = yield "i1";
    got += x;
}

function* outer() {
    yield* inner();
    yield "o1";
}

function* pair() {
    const a = yield 1;
    const b = yield 2;
    return a + "," + b;
}

function* joined() {
    const r = yield* pair();
    got += "|" + r;
}

function* plain() {
    yield 0;
    yield* [1, 2];
    yield 3;
}

function main() {
    const g = outer();
    assert(g.next().value == "i1", "first from the delegate");
    assert(g.next("hello").value == "o1", "then its own");
    assert(got == "hello", "the value handed on");

    const j = joined();
    j.next();
    j.next("x");
    j.next("y");
    assert(got == "hello|x,y", "handed on where the yield*'s value is used");

    let all = "";
    for (const v of plain()) all += v;
    assert(all == "0123", "a delegate whose next() takes nothing");

    print("done.");
}
