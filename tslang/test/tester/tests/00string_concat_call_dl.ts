// `a.concat(b, c)` of strings is the concatenation `a + b + c` (#2573): the library's function made an array of
// its arguments for each call, cloned the receiver and copied each text in a loop.
export function joined(a: string, b: string): string {
    return a.concat(b);
}

export function three(a: string, b: string, c: string): number {
    return a.concat(b, "-", c).length;
}

// (what is no string is the library's to convert, and so is a spread)
export function mixed(a: string, n: number): string {
    return a.concat(<any>n);
}

export function spread(a: string, parts: string[]): string {
    return a.concat(...parts);
}

class Bag {
    items: string[] = [];
    concat(other: string): Bag {
        this.items.push(other);
        return this;
    }
}

let calls = 0;
function next(s: string): string {
    calls++;
    return s + calls;
}

function main() {
    assert(joined("ab", "cd") == "abcd" && joined("", "") == "" && joined("x", "") == "x" && joined("", "y") == "y", "two");
    assert(three("ab", "cd", "e") == 6 && "a".concat("b", "c", "d") == "abcd", "several");
    assert(mixed("n=", 5) == "n=5" && spread("a", ["b", "c"]) == "abc" && spread("a", []) == "a", "the library's");
    assert("x".concat() == "x", "no argument");

    // each part is evaluated once, in order
    assert(next("a").concat(next("b"), next("c")) == "a1b2c3" && calls == 3, "order");

    // a method of the program's with that name is its own
    const bag = new Bag();
    assert(bag.concat("p").concat("q").items.length == 2, "a class's concat");

    // arrays are not texts
    assert([1, 2].concat([3]).length == 3, "an array's concat");

    let s = "";
    for (let i = 0; i < 5; i++) s = s.concat("<", "" + i, ">");
    assert(s == "<0><1><2><3><4>", "in a loop");

    print("done.");
}
