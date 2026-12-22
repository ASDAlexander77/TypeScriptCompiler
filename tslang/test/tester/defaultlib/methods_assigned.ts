// a method member of an object type that is assigned to (#2221)
type Sink = { next(v: number): void; done?(): string };
const k: Sink = { next(v) { console.log("own", v); } };
k.next(1);
k.next = v => console.log("got", v);
k.next(4);
console.log(k.done?.());
const word = "ended";
k.done = () => word + "!";
console.log(k.done(), k.done?.().length);

// wrapped, the one before kept
function trace(sink: Sink, name: string) {
    const before = sink.next;
    sink.next = v => { console.log(name, v); before(v + 1); };
}
trace(k, "outer");
k.next(7);

// a literal of no type written
const counter = { calls: 0, bump(by: number) { return by + 1; } };
const times = 3;
counter.bump = by => by * times;
console.log(counter.bump(5), Object.keys(counter));

// written through an assertion of an any, in an object inside too (#2353)
const box = { a: 1, s: "x", n: { q: 1, list: [{ d: 2 }] } };
const any: any = box;
const typed = any as { a: number; s: string; n: { q: number; list: { d: number }[] } };
typed.s = "y";
typed.n.q = 5.5;
typed.n.list[0].d = 7;
console.log(box.s, box.n.q, box.n.list[0].d);
console.log("done.");
