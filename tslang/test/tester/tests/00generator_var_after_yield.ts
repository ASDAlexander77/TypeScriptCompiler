// A `var` declared in a block of a generator - a catch clause, a try, a plain block - and read after a yield. It is a
// variable of the whole function, declared in front of the generator's switch, and under -mm=rc the store that gives
// an owning variable its empty value ran there on every turn: after a yield a string `var` read null.
function fails(code: number): number { throw "t" + code; }

function* inCatch(code: number) {
    try { fails(code); } catch (x) { var text = "s" + code; }
    yield 1;
    assert(text == "s" + code, "a var of a catch clause, after a yield");
    yield 2;
    assert(text == "s" + code, "a var of a catch clause, after two yields");
}

function* inTry(code: number) {
    try { var text = "s" + code; fails(code); } catch (x) { }
    yield 1;
    assert(text == "s" + code, "a var of a try block, after a yield");
}

function* inBlock(code: number) {
    { var text = "s" + code; var items = [code, code + 1]; }
    yield 1;
    assert(text == "s" + code && items.length == 2 && items[1] == code + 1, "a var of a block, after a yield");
    text = text + "!";
    yield 2;
    assert(text == "s" + code + "!", "a var of a block, assigned between yields");
}

function* inLoop(count: number) {
    for (let i = 0; i < count; i++) {
        var last = "i" + i;
        yield i;
    }

    assert(last == "i" + (count - 1), "a var of a loop's body, after the loop's yields");
}

function main() {
    let seen = "";
    for (const v of inCatch(4)) seen += v;
    for (const v of inTry(5)) seen += v;
    for (const v of inBlock(6)) seen += v;
    for (const v of inLoop(3)) seen += v;
    assert(seen == "12112012", "every generator ran through");

    print("done.");
}
