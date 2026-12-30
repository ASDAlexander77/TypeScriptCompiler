// A `yield` whose type says it may be undefined, where next() is given nothing (#2752)
let got = "";
function put(text: string) { got += text + ";"; }

function main() {
    function* h(): Generator<number, void, number | undefined> { const a = yield 1; put(`${a ?? "u"}`); }
    const j = h(); j.next(); j.next();
    const l = h(); l.next(); l.next(0);
    function* s(): Generator<number, void, string> { const a = yield 1; put(`${a}`); }
    const k = s(); k.next(); k.next("t");
    assert(got == "u;0;t;", got);
    print("done.");
}

main();
