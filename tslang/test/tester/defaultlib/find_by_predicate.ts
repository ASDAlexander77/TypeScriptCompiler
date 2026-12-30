// `find` and `findLast` with a type predicate give what it says, or undefined, as `filter` does (#2787)
class Shape { name = "s"; }
class Rect extends Shape { w = 2; h = 3; }

function sizes(l: Shape[]): string {
    const isRect = (s: Shape): s is Rect => s instanceof Rect;
    const first = l.find(isRect);
    const last = l.findLast((s): s is Rect => s instanceof Rect);
    return (first ? "" + first.w : "none") + (last ? "" + last.h : "none");
}

function firstNumber(l: (number | string)[]): number {
    const r = l.find((s): s is number => typeof s === "number");
    return r === undefined ? -1 : r + 1;
}

function lastText(l: (number | string)[]): number {
    const r = l.findLast((s): s is string => typeof s === "string");
    return r ? r.length : -1;
}

function widened(l: Shape[]): number {
    const r = l.find((s): s is Rect => s instanceof Rect);
    if (r) { r.w += 5; }
    return (l[0] as Rect).w;
}

function main() {
    assert(sizes([new Shape(), new Rect()]) == "23" && sizes([new Shape()]) == "nonenone");
    assert(firstNumber(["q", 7, 8]) == 8 && firstNumber(["q"]) == -1);
    assert(lastText([1, "ab", 2]) == 2 && lastText([1]) == -1);
    assert(widened([new Rect()]) == 7);
    // (no predicate: the element)
    const plain = [1, 2, 3].find(x => x > 1);
    assert(plain == 2);
    print("done.");
}
