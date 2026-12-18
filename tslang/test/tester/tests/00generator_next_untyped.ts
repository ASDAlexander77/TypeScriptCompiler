// a generator with no type written: next() takes what its yields are given to (#1757)
function* sum() {
    let total = 0;
    while (true) {
        const x: number = yield total;
        total += x;
    }
}

function* names() {
    const a: string = yield 1;
    print(a);
    yield a.length;
}

function* none() {
    yield 1;
    yield 2;
}

function main() {
    const s = sum();
    s.next();
    assert(s.next(5).value == 5 && s.next(7).value == 12, "sent numbers");

    const n = names();
    n.next();
    assert(n.next("abc").value == 3, "a sent string");

    let count = 0;
    for (const v of none()) {
        count += v;
    }

    assert(count == 3, "nothing sent");
    print("done.");
}
