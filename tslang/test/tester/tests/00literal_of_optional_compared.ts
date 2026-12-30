// A value of a type with one literal and undefined (`false | undefined`, `"s" | undefined`), compared with that literal:
// it was never equal

function stop(b: boolean): void | false {
    if (b) return false;
}

const each = (xs: number[], f: (x: number, i: number) => void | false) => {
    let seen = 0;
    let i = 0;
    for (const x of xs) {
        seen++;
        if (f(x, i++) === false) break;
    }
    return seen;
};

function word(b: boolean): "s" | undefined {
    return b ? "s" : undefined;
}

type R = { ok?: true; e?: "bad" };

function main() {
    assert(stop(true) === false, "false");
    assert(!(stop(false) === false), "no value is not false");
    assert(stop(false) !== false, "not equal");
    assert(each([5, 6, 7], (x, i) => { if (i == 1) return false; }) == 2, "a callback that stops a loop");
    assert(each([5, 6, 7], x => { x + 1; }) == 3, "one that does not");

    assert(word(true) === "s" && !(word(false) === "s"), "a string");
    assert("s" === word(true) && word(true) !== "t", "the other way round");

    let a: 1.5 | undefined = 1.5;
    assert(a === 1.5 && !(a !== 1.5), "a number");
    let t: true | undefined = true;
    let u: true | undefined = true;
    let v: true | undefined;
    assert(t === u && t !== v, "two of them");

    const r: R = { ok: true, e: "bad" };
    const q: R = {};
    assert(r.ok === true && r.e === "bad", "fields");
    assert(!(q.ok === true) && !(q.e === "bad"), "fields not given");

    let f: false | undefined = false;
    let where = "";
    switch (f) {
        case false: where = "F"; break;
        default: where = "D";
    }
    assert(where == "F", "a switch");
}

main();
print("done.");
