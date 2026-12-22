// Rest parameters: a tuple with an optional element (#2124), a tuple with a rest spread into a call (#2135), an arrow
// field of a generic class (#2130) and a function held by an any
class Queue<T> {
    items: T[] = [];
    add = (...x: T[]) => { this.items.push(...x); return this.items.length; };
}

const count = (...args: [number, string?]) => args.length;
const joined = (s: string, ...n: number[]) => s + n.join("+");
function many(...a: (string | number)[]) { return a.length; }

function main() {
    assert(count(1) == 1, "the optional one left out");
    assert(count(1, "a") == 2, "the optional one given");

    const tuple: [string, ...number[]] = ["a", 1, 2];
    assert(joined(...tuple) == "a1+2", "a tuple with a rest");
    assert(many(...tuple) == 3, "into a rest parameter");
    assert(many(0, ...tuple, 9) == 5, "between other arguments");

    const q = new Queue<string>();
    assert(q.add("a", "b") == 2, "a rest arrow field of a generic class");
    assert(q.add() == 2 && q.items[1] == "b", "called with nothing");

    const f: any = (first: number, ...rest: string[]) => first + rest.length;
    assert(f(1, "a", "b") == 3, "a rest function in an any");
    assert(f(1) == 1, "its rest left out");
    print("done.");
}
