// `.then(cb)` on a call that returns nothing runs cb (#1238): the call's value is undefined, and a callback that
// returns nothing is given where one returning `any` is expected (R not inferred) as returning undefined. The default library's
// `then` runs its callback at once (GitHub #1144); this test declares the same, as it runs without the library.
function then<T, R>(this: T, onFulfilled: (value: T) => R): R {
    return onFulfilled(this);
}

function apply<T, R>(value: T, f: (value: T) => R): R {
    return f(value);
}

let seen = "";

function step(): void {
    seen += "s";
}

step().then(() => { seen += "t"; });

function main() {
    step().then(() => { seen += "u"; });

    const tag = "v";
    step().then(() => { seen += tag; });

    apply(5, () => { seen += "w"; });
    const n = apply(5, () => 7);
    assert(n == 7, "a result inferred from a callback that takes no parameters");

    assert(seen == "stsusvw", "callbacks ran in order");
    print("done.");
}
