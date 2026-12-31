// A getter runs once each time it is read, also when nothing uses what it gives, and not when its field is written (#2877)
let calls = 0;
let sets = 0;
class Base { v: number = 1; get p(): number { calls++; return this.v; } set p(x: number) { sets++; this.v = x; } }
class Derived extends Base { get p(): number { calls++; return this.v; } set p(x: number) { sets++; this.v = x; } }
class Fixed { static v: number = 1; static get p(): number { calls++; return Fixed.v; } static set p(x: number) { sets++; Fixed.v = x; } }
interface Has { p: number; }
class Impl implements Has { v: number = 1; get p(): number { calls++; return this.v; } set p(x: number) { sets++; this.v = x; } }
class Holder { b: Base = new Base(); get q(): Base { calls++; return this.b; } }
function make(): Has { return new Impl(); }
function use(x: number) { }

function check(wantCalls: number, wantSets: number, what: string) {
    assert(calls == wantCalls && sets == wantSets, what);
    calls = 0;
    sets = 0;
}

function ofClass() {
    const o = new Base();
    const a = o.p; check(1, 0, "class: unused const");
    o.p; check(1, 0, "class: statement");
    o.p = 5; check(0, 1, "class: written");
    o.p += 2; check(1, 1, "class: +=");
    o.p++; check(1, 1, "class: ++");
    o.p ||= 3; check(1, 0, "class: ||=");
    o.p ??= 3; check(1, 0, "class: ??=");
    o.p &&= 3; check(1, 1, "class: &&=");
    void o.p; check(1, 0, "class: void");
    const t = `${o.p}`; check(1, 0, "class: in a text");
    if (o.p) { use(1); } check(1, 0, "class: if");
}

function ofVirtual() {
    const o: Base = new Derived();
    const a = o.p; check(1, 0, "virtual: unused const");
    o.p; check(1, 0, "virtual: statement");
    o.p = 5; check(0, 1, "virtual: written");
    o.p += 2; check(1, 1, "virtual: +=");
    o.p ??= 3; check(1, 0, "virtual: ??=");
    const f = () => o.p; f(); check(1, 0, "virtual: arrow");
}

function ofStatic() {
    const a = Fixed.p; check(1, 0, "static: unused const");
    Fixed.p; check(1, 0, "static: statement");
    Fixed.p = 5; check(0, 1, "static: written");
    Fixed.p -= 2; check(1, 1, "static: -=");
    Fixed.p ||= 3; check(1, 0, "static: ||=");
}

function ofInterface() {
    const o: Has = make();
    const a = o.p; check(1, 0, "interface: unused const");
    o.p; check(1, 0, "interface: statement");
    -o.p; check(1, 0, "interface: negated");
    o.p = 5; check(0, 1, "interface: written");
    o.p += 2; check(1, 1, "interface: +=");
    o.p++; check(1, 1, "interface: ++");
    o.p ||= 3; check(1, 0, "interface: ||=");
    o.p ??= 3; check(1, 0, "interface: ??=");
    o.p &&= 3; check(1, 1, "interface: &&=");
    const xs = [1, 2, 3, 4, 5, 6]; xs[o.p]; check(1, 0, "interface: index");
}

function ofOthers() {
    const n = new Holder();
    n.q.p; check(2, 0, "nested: statement");
    n.q.p = 4; check(1, 1, "nested: written");
    n.q.p += 1; check(2, 1, "nested: +=");
    const o = { v: 1, get p(): number { calls++; return this.v; }, set p(x: number) { sets++; this.v = x; } };
    const a = o.p; check(1, 0, "literal: unused const");
    o.p; check(1, 0, "literal: statement");
    o.p = 5; check(0, 1, "literal: written");
    o.p += 5; check(1, 1, "literal: +=");
}

function main() {
    ofClass();
    ofVirtual();
    ofStatic();
    ofInterface();
    ofOthers();
    print("done.");
}
main();
