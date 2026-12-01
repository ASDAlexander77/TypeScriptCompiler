// A mixed array literal is typed as tsc types it (USER DECISION 2026-12-01, "contextual, like tsc"): an array of the
// union of its elements' types - `[1, "a"]` is `(s32 | string)[]`, `[3, { a: 4 }]` is `(s32 | { a: s32 })[]` - unless
// the context asks for a tuple: destructured (`const [a, b] = [1, "a"]`), given to a tuple parameter or pushed into an
// array of tuples. An element read out of one is told by its tag.
type Pair = [string, number];

function takesPair(p: Pair) {
    return p[0].length + p[1];
}

class Named {
    constructor(public name: string, public values: number[]) {}
}

// (as Reflect.construct: the arguments, a `(string | number[])[]`, spread into the constructor - each element cast
// to its parameter by what it holds)
function construct<C, A>(target: C, argumentsList: A) {
    return new target(...argumentsList);
}

function main() {
    for (let i = 0; i < 3; i++) {
        // an array: it grows, and takes either member
        const m = [i, "s" + i];
        m.push("t");
        m.push(7);
        assert(m.length == 4, "array of a union grows");
        assert(m[0] == i && m[1] == "s" + i && m[2] == "t" && m[3] == 7, "elements told by their tags");

        // a primitive and an object shape
        const o = [3, { a: 4 + i }];
        const second = o[1];
        assert(typeof second != "number", "the shape is not a number");
        const u: number | { a: number } = i == 0 ? 5 : { a: i };
        assert(i == 0 ? u == 5 : typeof u != "number", "primitive or shape");

        // destructured: a tuple, each element of its own type
        const [n, s] = [i, "d" + i];
        assert(n + 1 == i + 1 && s.length == 2, "destructured as a tuple");
        let x = 1;
        let y = "y";
        [x, y] = [2, "z" + i];
        assert(x == 2 && y == "z" + i, "assigned as a tuple");

        // a tuple where the context asks for one
        assert(takesPair(["ab", i]) == 2 + i, "tuple parameter");
        const pairs: Pair[] = [];
        pairs.push(["c" + i, i]);
        assert(pairs[0][0] == "c" + i && pairs[0][1] == i, "pushed into an array of tuples");
    }

    const named = construct(Named, ["a", [1, 2]]);
    assert(named.name == "a" && named.values.length == 2 && named.values[1] == 2, "spread into a constructor");

    print("done.");
}
