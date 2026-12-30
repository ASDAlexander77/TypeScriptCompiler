// A `yield` whose type says it may be undefined, where next() is given nothing (#2752)
let got = "";
function put(text: string) { got += text + ";"; }

function main() {
    const it = (function* () { while (true) { const got: number | undefined = yield 1; put(`${got === undefined} ${got ?? 7}`); } })();
    it.next(); it.next(); it.next(5); it.next();
    assert(got == "true 7;false 5;true 7;", got);
    print("done.");
}

main();
