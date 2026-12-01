// --sanitize=address under rc and own, more of what LeakSanitizer found given back by nothing (leaks.ts has the first):
// each case is called in a loop, so a block lost on every call is reported even when the last one is still on the stack

// a class expression's object (`new` of it), and one given as a default
function classExpression(): number {
    const C = class { v = "c" + 1; };
    const o = new C();
    return o.v.length;
}

// a constant array copied to the heap for a generic parameter, given and kept (-mm=own: a use after free once kept)
function first<T>(items: T[]): T { return items[0]; }
class Holder<T> { constructor(public items: T[]) {} }
function mk<T>(xs: T[]) { return new Holder(xs); }

// an array spread into fixed parameters (rc: a box freed before the call read it)
function take2(a: any, b: any): number { return a == 1 && b == 2 ? 1 : 0; }

// a destructuring default's array
function drawText({ text = "someText", location: [x, y] = [1, 2] }): number { return text.length + x + y; }

// an array inside a tuple literal given to a call (rc)
function g(t: [number, number[]]) { return t[1].length; }

// a write through a key union stores into one of the fields (rc: every key but the first retained again)
class Item { constructor(public n: number) {} }
class Pair { item: Item = new Item(0); other: Item = new Item(0); }
function itemKey(i: number): "item" | "other" { return i % 2 == 0 ? "item" : "other"; }

// a rest of a constant array (rc)
function restOf(): number { const [a, b, ...none] = [1]; return none.length; }

// a `delete` in one branch (rc: the other branch leaked the object)
class Cell { value = 0; }

// a temporary of the blocks around a `using` block a throw leaves
class Res { constructor(public name: string) {} [Symbol.dispose]() { } }
function throwThroughUsing(pre: string) {
    let t = pre + 1;
    {
        using a = new Res("a");
        throw 1;
    }
}

// a constructor that throws in a `using`: the object nothing holds yet
class Boom { constructor(fail: boolean) { if (fail) { throw 1; } } [Symbol.dispose]() { } }
function constructorThrows() { using r = new Boom(true); }

// a number printed into a string field (-mm=own: freed twice)
function numberField(): string {
    const o: { v: string }[] = [{ v: 3 }];
    return o[0].v;
}

// `let s: string;` given a new string later (-mm=own)
function keepLater(n: number): string {
    let kept: string;
    {
        const made = "v" + n;
        kept = made;
    }
    return kept + "!";
}

// `let v: number[] | string;` given an array later (-mm=own: the slot owned nothing, the array leaked)
function unionLater(n: number): number {
    let v: number[] | string;
    v = [n, 5, 6];
    if (typeof v === "array") {
        return v.length;
    }

    return 0;
}

function main() {
    for (let i = 0; i < 4; i++) {
        assert(classExpression() == 2, "class expression");
        assert(first(["a", "b"]) == "a", "generic first");
        assert(mk([1, 2, 3]).items.length == 3, "kept by the callee");
        let n: number[] = [1, 2];
        assert(take2(...n) == 1, "spread into fixed parameters");
        assert(drawText({}) == 11, "destructuring default");
        assert(g([i, [1, 2]]) == 2, "array in a tuple");
        const p = new Pair();
        p[itemKey(i)] = new Item(5);
        assert(restOf() == 0, "rest of a constant array");
        const c = new Cell();
        if (i % 2 == 0) { delete c; } else { c.value = i; }
        try { throwThroughUsing("p"); } catch (e) { }
        try { constructorThrows(); } catch (e) { }
        assert(numberField() == "3", "number field");
        assert(keepLater(i) == "v" + i + "!", "let given later");
        assert(unionLater(i) == 3, "union let given later");
    }

    print("done.");
}
