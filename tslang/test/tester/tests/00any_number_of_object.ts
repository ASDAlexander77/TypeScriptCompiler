// The number of an object an `any` holds is given by the object's own class: its [Symbol.toPrimitive]("number"), or its
// valueOf when it has none (#2617). An interface value is asked for the object behind it. [Symbol.toPrimitive] was passed
// over for valueOf in a class with both.

class Amount { constructor(public v: number) {} valueOf(): number { return this.v; } }
class Twice extends Amount { valueOf(): number { return this.v * 2; } }
class Kept extends Amount { }
class Plain { x = 1; }
class Both {
    [Symbol.toPrimitive](hint: string): number | string { return hint == "number" ? 1.5 : "text"; }
    valueOf(): number { return -1; }
}
class Throws { valueOf(): number { throw "own error"; } }
abstract class Shape { abstract valueOf(): number; }
class Square extends Shape { valueOf(): number { return 11; } }
class Held<T> { constructor(public t: T) {} valueOf(): number { return 12; } }
interface HasV { v: number; }

function numberOf(x: any): string {
    try {
        return `${<number>x}`;
    } catch (e) {
        return `threw ${<string>e}`;
    }
}

function main() {
    assert(numberOf(new Amount(7)) == "7");
    assert(numberOf(new Twice(7)) == "14", "a subclass's own valueOf");
    assert(numberOf(new Kept(8)) == "8", "an inherited valueOf");
    assert(numberOf(new Square()) == "11", "an abstract class's");
    assert(numberOf(new Held<string>("a")) == "12");
    assert(numberOf(new Held<number>(1)) == "12");
    assert(numberOf(new Plain()) == "threw Can't cast from any type", "no number of its own");
    assert(numberOf(new Throws()) == "threw own error", "what valueOf throws");

    const none: Amount | null = null;
    assert(numberOf(none) == "0");

    const seen: HasV = new Twice(4);
    assert(numberOf(seen) == "8", "the object behind an interface");

    // [Symbol.toPrimitive] before valueOf
    const both = new Both();
    assert(numberOf(new Both()) == "1.5");
    assert(+both == 1.5);
    assert(both * 2 == 3);
    assert(<s32>both == 1);
    assert(`${both}` == "text");

    const x: any = new Amount(7);
    assert(x * 2 == 14);
    assert(x > 3);

    let sum = 0;
    for (let i = 0; i < 100; i++) {
        const a: any = new Amount(i);
        sum += <number>a;
    }

    assert(sum == 4950);
    print("done.");
}
