// `await` of an expression typed `never` - a call of a function that doesn't return, such as
// `await Promise.reject(new Error("x"))`, whose result is `Promise<never>` - crashed the compiler
// (GitHub #1204): an async function's body runs in a try, so the call is an invoke, which was given
// a `void` result, and the awaited value's variable was an alloca of `void`. A `never` result is no
// value now, and a `never` variable a byte that holds its place.

function fail(): never {
    throw 1;
}

const arrow = (): never => {
    throw 2;
};

async function viaAwait() {
    await fail();
}

async function viaArrow() {
    await arrow();
}

function viaCallback(f: () => never): s32 {
    try {
        f();
    } catch (e) {
        return 3;
    }

    return 0;
}

async function main() {
    let caught = 0;
    try {
        await viaAwait();
    } catch (e) {
        caught++;
    }

    try {
        await viaArrow();
    } catch (e) {
        caught++;
    }

    try {
        fail();
    } catch (e) {
        caught++;
    }

    assert(caught == 3);
    assert(viaCallback(fail) == 3);
    assert(viaCallback(arrow) == 3);
    print("done.");
}
