// TSLANG 235 (see 00tslang_issue_235.ts): a variable narrowed before a loop and written in it, of types -mm=own takes
// too. Its type in the loop is what it is narrowed to and what the loop writes, as tsc takes it at the loop's head.

// a `typeof` narrowing, the loop giving it a member of another type
function typeofNarrowed(): string {
    let x: string | number = 1;
    let t = "";
    if (typeof x === "number") {
        for (let k = 0; k < 2; k++) { t += `${typeof x} `; x = "s"; }
    }

    return t;
}

// the loop writes a member of the type it is narrowed to: it stays narrowed to that (tsc's type at the loop's head)
function keepsNarrowed(x: string | number): string {
    if (typeof x === "number") {
        for (let k = 0; k < 3; k++) { x = x + 1; }
        return `${x * 2}`;
    }

    return x;
}

function* gen() { yield 1; yield 2; }

// `for...of` an iterator and `for...in`
function iteratorAndKeys(): string {
    let x: string | number = 1;
    let s = "";
    if (typeof x === "number") {
        for (const v of gen()) { s += `${typeof x}${v} `; x = "s"; }
    }

    let y: string | number = 1;
    const o = { a: 1, b: 2 };
    if (typeof y === "number") {
        for (const k in o) { s += `${typeof y}${k} `; y = "s"; }
    }

    return s;
}

function main() {
    const t = typeofNarrowed();
    print(t);
    assert(t == "number string ");

    const kn = keepsNarrowed(1);
    print(kn);
    assert(kn == "8");

    const ik = iteratorAndKeys();
    print(ik);
    assert(ik == "number1 string2 numbera stringb ");

    print("done.");
}
