// Promise.any of an async function that only throws and one that gives a number (#2014): the first one's value is
// `undefined`, as in JavaScript - made an `any`, the result was one, and the settled array of the two failed to
// compile ("failed to legalize ts.Cast", "cast from array type ... is not supported"). `print` given for an `any`,
// as `p.then(print)` of a promise of a type not known gives it, was no value.
async function bad() {
    throw new Error("no");
}

async function v(x: number) {
    return x;
}

async function first() {
    return await Promise.any([bad(), v(3)]);
}

async function noneFulfilled() {
    try {
        return await Promise.any([bad(), bad()]);
    } catch (e) {
        return "all rejected";
    }
}

function main() {
    let got = 0;
    first().then((x) => { got = x + 1; });
    assert(got == 4, "the first fulfilled value");
    let failed = "";
    noneFulfilled().then((s) => { failed = "" + s; });
    assert(failed == "all rejected", "none fulfilled");
    first().then(print);
    const f: any = print;
    assert(typeof f == "function", "print as an any");
    print("done.");
}
