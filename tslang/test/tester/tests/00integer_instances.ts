// An instance whose type arguments were inferred from whole numbers is one of numbers when a fraction is put into it, or it is
// given where one of numbers is wanted (#3106); a value given for `{}` keeps what it is (#3107)
class Box<T>
{
    v: T;
    constructor(v: T) { this.v = v; }
    set(v: T) { this.v = v; }
    map<U>(f: (v: T) => U): Box<U> { return new Box<U>(f(this.v)); }
}

class Stack<T>
{
    private items: T[] = [];
    constructor(...items: T[]) { for (const item of items) this.items.push(item); }
    push(...items: T[]) { for (const item of items) this.items.push(item); return this; }
    at(i: int) { return this.items[i]; }
    get size() { return this.items.length; }
}

class Pair<A, B>
{
    a: A;
    b: B;
    constructor(a: A, b: B) { this.a = a; this.b = b; }
}

class Held<T>
{
    value: T;
    constructor(value: T) { this.value = value; }
    replace(value: T) { this.value = value; }
}

function valueOf(b: Box<number>) { return b.v; }
function half(s: Stack<number>) { return s.at(0) / 2; }
function kind(x: {}) { return typeof x === "string" ? "text" : typeof x === "number" ? "number" : "other"; }

class Keeper
{
    private box = new Box(0);
    add(by: number) { this.box.set(this.box.v + by); return this.box.v; }
}

function main()
{
    const written = new Box(1); written.v = 2.5;
    assert(written.v == 2.5, "a field");
    const given = new Box(1); given.set(0.5);
    assert(given.v == 0.5, "a method");
    const passed = new Box(3);
    assert(valueOf(passed) == 3 && valueOf(new Box(4)) == 4, "given as one of numbers");

    const stack = new Stack(1, 2); stack.push(3, 4.5);
    assert(stack.at(3) == 4.5 && half(stack) == 0.5 && stack.size == 4, "a rest parameter");

    const pair = new Pair(1, "x"); pair.a = 1.5;
    assert(pair.a == 1.5 && pair.b == "x", "one of two type parameters");

    const point = new Held({ x: 1, y: 2 }); point.replace({ x: 0.25, y: 3 });
    assert(point.value.x == 0.25 && point.value.y == 3, "an object");
    point.value.y = 1.75;
    assert(point.value.y == 1.75, "a field of an object held");

    const list = new Held([1, 2]); list.value.push(2.5);
    assert(list.value[2] == 2.5, "a list held");

    const keeper = new Keeper(); keeper.add(0.25);
    assert(keeper.add(0.5) == 0.75, "a field's");

    const eighth = new Box(1).map((x) => x / 8);
    assert(eighth.v == 0.125, "of what a callback gives");

    // (one of whole numbers only stays so)
    const whole = new Box(7); whole.set(9);
    assert(whole.v == 9, "whole numbers");

    assert(kind("s") == "text" && kind(1.5) == "number" && kind({ a: 1 }) == "other", "{}");

    print("done.");
}

main();
