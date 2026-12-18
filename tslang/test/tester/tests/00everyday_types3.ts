// Everyday programs: what each is given and gives was wrong with nothing said, or refused
function plain() {}

// a function is itself (#1644)
function sameFunctions() {
    const count = () => 1;
    const other = () => 2;
    const again = count;
    assert(plain === plain && count === again && count !== other && !(count !== again));
    const list = [plain, optionalTuples];
    assert(list[1] !== list[0] && list[0] === plain);
}

// a method of a spread object is called with the new one (#1619), and one written after the spread is the one it has
function spreadMethods() {
    const base = { n: 1, get() { return this.n; } };
    const copy = { ...base, n: 5 };
    assert(copy.get() == 5 && base.get() == 1);
    const second = { ...base };
    second.n = 8;
    assert(second.get() == 8 && base.get() == 1);
    const replaced = { ...base, get() { return this.n + 100; } };
    assert(replaced.get() == 101);
}

// a constraint names the function's own type parameter, not the caller's of that name (#1645)
function same<V extends T, T>(t: T): t is V {
    return true;
}

function inner<T, V = number>(a: T, n: number) {
    return same<V, number>(n) ? "yes" : "no";
}

function optionalTuples(pair?: [string?, number?]) {
    const none: [string?, number?] = [];
    const given = pair || [];
    return none.length + given.length;
}

// `as const` pairs are tuples (#1633)
function constPairs() {
    const item = { v: 3 };
    const [key, value] = ["k" + 1, item] as const;
    assert(key == "k1" && value.v == 3);
}

// keys asserted to be what they are (#1638)
function keysOf() {
    const x = { p: 1, q: 2 };
    let sum = 0;
    for (const k of Object.keys(x) as (keyof typeof x)[]) {
        sum += x[k];
    }

    assert(sum == 3);
}

function main() {
    sameFunctions();
    spreadMethods();
    assert(inner("s", 1) == "yes");
    // (an optional element of a tuple is there only when given: `[]` has length 0, as in JavaScript, #1882)
    assert(optionalTuples() == 0 && optionalTuples(["a", 1]) == 2);
    constPairs();
    keysOf();
    print("done.");
}
