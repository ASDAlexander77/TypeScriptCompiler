// The elements of an array literal: objects one of which has fields the other lacks are one shape with them optional
// (#1774, #1776), as are objects whose number fields are integers in some (#1786, #1778), and arrays of arrays whose
// element types one includes the other (#1785). A for...in key of an array is a string (#1792). An array asserted as
// a tuple is one of its first elements (#1791). `T extends { length: number }` takes a string (#1789), and a generic
// type alias whose parameters all have defaults is named with none (#1779).

function check(o: { age?: number }) {
    return o.age === undefined ? -1 : o.age;
}

interface HasLen {
    length: number;
}

function longest<T extends HasLen>(a: T, b: T): T {
    return a.length >= b.length ? a : b;
}

type Box<T = number> = { v: T };

function unbox(b: Box) {
    return b.v;
}

function main() {
    const xs = [{ age: 3 }, {}];
    assert(check(xs[0]) == 3, "the field of the first");
    assert(check(xs[1]) == -1, "no field in the second");

    const ys = [{ a: 1, b: "x" }, { a: 2 }];
    assert(ys[1].b === undefined, "a field one lacks is undefined");
    assert(ys[0].b == "x", "and the other's is its own");

    const units = [{ u: 12.5 }, { u: 3 }];
    units[1].u = 0.25;
    assert(units[0].u + units[1].u == 12.75, "one shape of number fields");

    const lists = [{ n: "a", s: [90, 85] }, { n: "b", s: [] as number[] }];
    lists[1].s.push(1.5);
    assert(lists[0].s.length == 2 && lists[1].s[0] == 1.5, "an empty number[] beside an integer array");

    const nested = [[1], [2, [3]]];
    assert(nested.length == 2 && nested[1].length == 2, "arrays of arrays");

    const arr = ["x", "y"];
    let keys = "";
    for (const i in arr) {
        keys += i + 1;
        if (i === "1") keys += "!";
    }

    assert(keys == "0111!", "for...in keys are strings");

    const pair = arr as [string, string];
    assert(pair[0] == "x" && pair[1] == "y", "an array as a tuple");

    assert(longest("ab", "abc") == "abc", "strings have a length");
    assert(longest([1, 2], [3]).length == 2, "and arrays");

    assert(unbox({ v: 2.5 }) == 2.5, "the alias with its default");

    print("done.");
}
