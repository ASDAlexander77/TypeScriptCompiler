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
    const o: { v: string }[] = [{ v: <string>3 }];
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

// an object literal with a method, boxed on the heap (-mm=own: given back by nothing), given as an interface,
// returned, and one whose arrows capture locals (its box borrows them: emptied before the literal's end)
interface Scaler { w(x: number): number; }
function useScaler(s: Scaler) { return s.w(2); }
function literalMethod(i: number) { const a = { x: i, inc() { this.x = this.x + 1; } }; a.inc(); return a.x; }
function literalAsInterface(i: number) { const o = { k: i, w(x: number) { return x * this.k; } }; return useScaler(o); }
function literalReturned(i: number): Scaler { const o = { k: i, w(x: number) { return x + this.k; } }; return o; }
function literalCaptures(i: number) {
    const b = new Item(i);
    let k = 2;
    const q = { w: (x: number) => x * b.n + k };
    const r = q.w(1) + useScaler(q);
    return r + b.n;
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

// a literal array of strings spread into a push, an unshift or a splice (-mm=own: it and the array the call is given were given back by nothing)
function spreadStrings(i: number) {
    const ss: string[] = ["z"];
    ss.push(...["a" + i], "b");
    ss.unshift(...["c" + i]);
    ss.splice(1, 0, ...["d" + i, "e"]);
    return ss.length;
}

// an array spread over a fixed parameter and a rest one (-mm=own: the rest array was given back by nothing)
function firstIsNumber(a: any, ...rest: any[]) { return typeof a == "number" ? 1 : 0; }
function spreadOverRest(i: number) { let n: number[] = [i]; return firstIsNumber(...n); }

// a number given to a string field of a `const` (-mm=own: the text was given back by nothing)
function numberName(i: number) { const o: { name: string } = { name: <string>i }; const c: { name: string } = { name: <string>1 }; return o.name + c.name; }

// a closure boxed into `any`, cast back to a function or null and called (-mm=own: the box and the closure were given back by nothing)
function anyToNullableFunction(i: number) {
    const captured = i;
    const add: any = (n: number) => n + captured;
    const back = <((n: number) => number) | null>add;
    return back !== null ? back(1) : 0;
}

// a getter of a member some class declares `abstract` (-mm=rc: the abstract member's empty getter made every `name`
// getter's result look borrowed, and the string each returned with a count was given back by nothing)
abstract class Named2 { abstract name: string; }
class Square2 extends Named2 {
    private n = "square";
    get name() { return this.n; }
    set name(v: string) { this.n = v; }
}
function getterOfAbstract(i: number) { const s = new Square2(); s.name = "sq" + i; return s.name.length; }

// a spread copy or a new array literal an array builtin runs on in place (rc and own: the array was given back by
// nothing; under rc giving it back after its last read freed it before the loop ran)
function builtinOnNewArray(i: number) {
    const xs = ["a" + i, "b"];
    let n = 0;
    [...xs].forEach((x) => { n += x.length; });
    ["p" + i, "q"].forEach((x) => { n += x.length; });
    if ([...xs].some((x) => x == "b")) n++;
    if (["e" + i].every((x) => x.length == 2)) n++;
    return n + [...xs, "c"].reduce((a, x) => a + x.length, 0);
}

// object literals of data in an array literal given to a call (-mm=own: the literal was given back by nothing, and
// with it the text in its objects)
function countNamed(a: { s: string }[]) { return a.length; }
function objectLiteralsToCall(i: number) { return countNamed([{ s: "x" + i }, { s: "z" }]); }

// an array literal taken apart by a declaration or an assignment (-mm=own: the new text moved into the literal was
// given back by nothing)
function destructuredLiteral(i: number) {
    const [n, s] = [i, "d" + i];
    let x = 0, y = "";
    [x, y] = [2, "z" + i];
    return n + s.length + x + y.length;
}

// a literal of a number and a string spread into another array, and an element of `string | s32` kept where
// `string | number` is (-mm=own: the spread literal was given back by nothing under --di; the element's cast handed
// back a borrow own refused to store)
function countMixed(a: (number | string)[]) { return a.length; }
function unionSpread(i: number) {
    let n = 0;
    [...[1, 2, "u" + i]].forEach((x) => { n++; });
    const ys: (number | string)[] = [];
    ys.push(...[i, "y" + i]);
    const xs = ["a" + i, i];
    let u: string | number = xs[0];
    return n + ys.length + countMixed([...[1, "h" + i]]) + (typeof u == "string" ? 1 : 0);
}

// the result of a function that hands back a borrow of what it is given, kept (-mm=own refused it: "a value that
// borrows the result of 'id' cannot be stored"); each keeper takes a copy
class Holder { s: string = ""; }
function lend(s: string) { return s; }
function firstOf(a: string[]) { return a[0]; }
function lendMixed(s: string | number) { return s; }
function keptLentResults(i: number) {
    const xs = ["l" + i, "m"];
    const ys: string[] = [];
    ys.push(lend(xs[0]));
    ys.push(firstOf(xs));
    ys.push(lend(lend(xs[1])));
    const k = lend(xs[1]);
    ys.unshift(k);
    let u = lend(xs[0]);
    u = u + "!";
    const h = new Holder();
    h.s = lend(xs[0]);
    h.s = firstOf(xs);
    const mixed = ["n" + i, i];
    const ms: (string | number)[] = [];
    ms.push(lendMixed(mixed[0]));
    return ys.length + u.length + h.s.length + ms.length;
}

// an array literal of a runtime array and an all-literal one (`[["a" + i, "b"], ["c", "d"]]`): the literal one was
// stored as the constant's data, not as an array, and read past it; elements of `[k, 301349860000]` and `[k, 0]`,
// arrays of `string | s64` and `string | s32`, taken apart in a loop (own refused the widening cast's result)
type Num = TypeOf<1>;
function arraysOfArrays(i: number) {
    const data = [["a" + i, "b"], ["c", "d"]];
    let n = 0;
    for (const [k, v] of data) n += k.length + v.length;
    const mixed = [["x" + i, 301349860000], ["y", 2]];
    for (const [k, v] of mixed) n += k.length;
    let boxed = new Num();
    delete boxed;
    // -mm=own: `delete` of a `const` box was dropped, and the box its debug variable kept alive (--di) leaked
    const boxedConst = new Num();
    delete boxedConst;
    // ...and one nothing reads or deletes: with --di its debug variable alone kept the allocation (rc, own, none)
    const boxedUnread = new Num();
    return n;
}

// the array a spread makes for one call, with elements behind the spread (-mm=own: it was given back by nothing when
// room was asked for in front of its pushes, #2591), and filled in two parts (#2604)
function lengths(xs: string[]) { let n = 0; for (const x of xs) n += x.length; return n; }
function restLengths(...xs: string[]) { return lengths(xs); }
function spreadsToCalls(i: number) {
    const xs = ["a" + i, "b"];
    return lengths([...xs]) + lengths([...xs, "c"]) + restLengths(...xs, "c") + restLengths(...xs, ...xs)
        + lengths([...xs, "d" + xs.push("e" + i), ...xs]);
}

// a local moved to another owner after a call that throws (-mm=own: the frame held it, and gave it back by nothing,
// #2606): named, returned, made in a loop, and an array filled around the call
class Kept { s: string; constructor(i: number) { this.s = "k" + i; } }
function failsAt(i: number, at: number) { if (i == at) throw "no"; return "f" + i; }
function movedToName(i: number) { const k = new Kept(i); const t = failsAt(i, 1); const other = k; return other.s.length + t.length; }
function movedToResult(i: number): Kept { const k = new Kept(i); failsAt(i, 1); return k; }
function movedInLoop(i: number) {
    const all: Kept[] = [];
    for (let j = 0; j < 3; j++) { const k = new Kept(j); failsAt(j, i); all.push(k); }
    return all.length;
}
function readInFinally(i: number): Kept { let n = 0; const k = new Kept(i); try { failsAt(i, 1); } finally { n += k.s.length; } return k; }
// ...and not twice, where a `finally` that does not read it throws as well
function finallyThrowsToo(i: number): Kept { const k = new Kept(i); try { failsAt(i, 1); } finally { if (i == 1) failsAt(i, 1); } return k; }
class Keeper {
    all: Kept[] = [];
    keep(k: Kept, i: number) { try { failsAt(i, 1); } finally { if (i == 1) failsAt(i, 1); } this.all.push(k); return this.all.length; }
}
function filledAround(i: number): string[] { const xs = ["a" + i, "b"]; return [...xs, failsAt(i, 1), ...xs]; }
function thrownBeforeMove(i: number) {
    let n = 0;
    try { n += movedToName(i); } catch (e) { n += 100; }
    try { n += movedToResult(i).s.length; } catch (e) { n += 100; }
    try { n += movedInLoop(i); } catch (e) { n += 100; }
    try { n += readInFinally(i).s.length; } catch (e) { n += 100; }
    try { n += finallyThrowsToo(i).s.length; } catch (e) { n += 100; }
    try { n += new Keeper().keep(new Kept(i), i); } catch (e) { n += 100; }
    try { n += filledAround(i).length; } catch (e) { n += 100; }
    return n;
}

// a library's method, a function of `this`, called on an array made for the call (-mm=own: given back by nothing, #2607)
function eachOf<T>(this: T[], f: (x: T) => void) { for (const x of this) f(x); }
function methodOnNewArray(i: number) {
    const xs = ["a" + i, "b"];
    let n = 0;
    [...xs].eachOf((x) => { n += x.length; });
    [...xs, "c" + i].eachOf((x) => { n += x.length; });
    ["d" + i, "e"].eachOf((x) => { n += x.length; });
    return n;
}

function main() {
    for (let i = 0; i < 4; i++) {
        assert(literalMethod(i) == i + 1, "literal with a method");
        assert(literalAsInterface(i) == 2 * i, "literal given as an interface");
        assert(literalReturned(i).w(1) == i + 1, "literal returned");
        assert(literalCaptures(i) == 4 * i + 4, "literal capturing locals");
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
        assert(spreadStrings(i) == 6, "strings spread into a push");
        assert(spreadOverRest(i) == 1, "spread over a rest parameter");
        assert(numberName(i) == i + "1", "number in a string field");
        assert(anyToNullableFunction(i) == i + 1, "any cast back to a function or null");
        assert(getterOfAbstract(i) == 3, "getter of an abstract member");
        assert(builtinOnNewArray(i) == 12, "array builtin on a new array");
        assert(objectLiteralsToCall(i) == 2, "object literals given to a call");
        assert(destructuredLiteral(i) == i + 6, "array literal taken apart");
        assert(unionSpread(i) == 8, "union spread");
        assert(spreadsToCalls(i) == 27, "spreads given to calls");
        assert(thrownBeforeMove(i) == (i == 1 ? 700 : i == 3 ? 19 : 116), "thrown before a move");
        assert(methodOnNewArray(i) == 11, "library method on a new array");
        assert(keptLentResults(i) == 10, "kept lent results");
        assert(arraysOfArrays(i) == 6 + 2 * ("" + i).length, "arrays of arrays");
    }

    print("done.");
}
