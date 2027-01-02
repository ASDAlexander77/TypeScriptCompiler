// an override that declares no result type gives less than the base's method does: called through the base, its result is
// converted (#3090); and a class's method for an interface's (#3091)
class Base {
    text(): string | undefined { return undefined; }
    size(): { a: number } { return { a: 0 }; }
    some(): number | string { return 0; }
    what(): any { return 0; }
    list(): number[] { return []; }
    later(): (() => number) | null { return null; }
    flag(): boolean | undefined { return undefined; }
    get prop(): number | string { return 1; }
    args(k: number, o?: string): string | null { return null; }
    self(): Base | null { return null; }
    object(): object { return { a: 1 }; }
}
class Part extends Base {
    k = 4;
    text() { return "q"; }
    size() { return { a: 3, b: "more" }; }
    some() { return "s"; }
    what() { return "w"; }
    list() { return [1, 2]; }
    later() { return () => this.k; }
    flag() { return true; }
    get prop() { return "p"; }
    args(k: number) { return "b" + k; }
    self() { return this; }
    object() { return { a: 1.5, b: 2 }; }
}
class Last extends Part {
    some() { return "last"; }
    object() { return { ...super.object(), b: 7 }; }
}
function show(b: Base) {
    const f = b.later();
    console.log(b.text(), b.size().a / 2, b.some(), b.what(), b.list().length, f ? f() : "none", b.flag(), b.prop,
        b.args(1, "x"), b.self() === b, JSON.stringify(b.object()));
}
show(new Base());
show(new Part());
show(new Last());
const part = new Part();
console.log(part.size().b, part.prop.length, part.object().b, part.list()[1]);

abstract class Node1<T> {
    abstract value(): T | undefined;
    twice() { const x = this.value(); return x === undefined ? "none" : String(x) + String(x); }
}
class Num extends Node1<number> { value() { return 1.5; } }
class Str extends Node1<string> { value() { return "s"; } }
console.log(new Num().twice(), new Str().twice(), new Num().value() + 1);

class Counter { *each(): Iterable<number> { yield 1; } async one(): Promise<number | string> { return 1; } }
class Steps extends Counter { k = 3; *each() { yield this.k; yield 6.5; } async one() { return "b"; } }
const counters: Counter[] = [new Counter(), new Steps()];
for (const c of counters) for (const x of c.each()) console.log(x);

interface Point { x: number; }
interface Source { get(): Point; toJSON(): object; held(): unknown; maybe(): object | null; }
class Fixed implements Source {
    get() { return { x: 1.5 }; }
    toJSON() { return { kind: "fixed" }; }
    held() { return [1, 2]; }
    maybe() { return new Part(); }
}
const s: Source = new Fixed();
console.log(s.get().x, JSON.stringify(s.toJSON()), JSON.stringify(s), JSON.stringify(s.held()), JSON.stringify(s.maybe()));

async function main() {
    for (const c of counters) console.log(await c.one());
    console.log("done.");
}
main();
