// `t[1] && "has"` of an optional element gives the element where it is false: undefined where it is absent, its
// own falsy value where it is there. It was the element's default - null, typeof "string" - with a warning
// "casting from optional (undefined) value" (#2000)
type T = [number, string?];

function main() {
    const a: T = [1];
    const r = a[1] && "has";
    assert(r === undefined, "an absent element");
    assert(typeof r == "undefined", "typeof an absent element");

    const b: T = [2, "x"];
    assert((b[1] && "has") == "has", "a present element");

    const e: T = [3, ""];
    assert((e[1] && "has") === "", "an empty string is false as it is");

    const n: [number, number?] = [4];
    assert((n[1] && 5) === undefined, "an absent number");
    const z: [number, number?] = [4, 0];
    assert((z[1] && 5) === 0, "a zero is false as it is");

    print("done.");
}
