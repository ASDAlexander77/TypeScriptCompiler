// A generic class used above a class its body names (#2834, #2837)

class Asks<T> {
    n: int = 0;
    next: Asks<T> | null = null;
    constructor(a: any = 0) { if (a instanceof Later) this.n = 1; }
    get(): int { return this.n; }
    isBase(a: any): boolean { return a instanceof LaterBase; }
    size(a: any): int { if (a instanceof Later) return a.size + a.b; return 0; }
    cast(a: any): int { const s = <Later>a; return s.size; }
    typed(later: boolean): boolean { const s: LaterBase = later ? new Later() : new LaterBase(); return s instanceof Later; }
    text(a: any): string { const s: Later | string = a instanceof Later ? a : "x"; return s instanceof Later ? "later" : s; }
}

class Reads<T> {
    made(): int { return Later.made; }
    four(): int { return Later.mk().four; }
}

class Child<T> extends Asks<T> { }

// each names the instance another way first
class Field { h: Asks<u8> | null = null; }
class Optional { h?: Asks<s8>; }
class List { h: Asks<u16>[] = []; }
class Parameter { m(p: Asks<s16>): int { return p.get(); } }
interface Named { h: Asks<string>; }

function fields(): int {
    const f = new Field();
    f.h = new Asks<u8>(new Later());
    const o = new Optional();
    o.h = new Asks<s8>(new Later());
    const l = new List();
    l.h.push(new Asks<u16>(new Later()));
    const n: Named = { h: new Asks<string>(new LaterBase()) };
    return f.h.get() + o.h.get() * 10 + l.h[0].get() * 100 + n.h.get() * 1000;
}

function bodies(): string {
    const a = new Asks<boolean>();
    const r = new Reads<number>();
    return `${a.get()} ${a.isBase(new Later())} ${a.isBase(1)} ${a.size(new Later())} ${a.cast(new Later())} ${a.typed(true)} ${a.typed(false)} ${a.text(new Later())} ${a.text(5)} ${r.made()} ${r.four()}`;
}

// a generic class of a function is finished there, with the function's own names
function inFunction(): int {
    class Local<T> {
        ask(a: any): int { return a instanceof Later ? Later.made : 0; }
    }

    const l = new Local<u8>();
    return l.ask(new Later()) * 10 + l.ask(1);
}

class LaterBase { b: int = 2; }

class Later extends LaterBase {
    static made: int = 3;
    size: int = 1;
    get four(): int { return 4; }
    static mk(): Later { return new Later(); }
}

function main() {
    assert(fields() == 111, "named by a field, an optional field, an array and an interface");
    assert(new Parameter().m(new Asks<s16>(new Later())) == 1, "named by a parameter");
    assert(new Child<number>(new Later()).get() == 1, "named by a base class");
    assert(inFunction() == 30, "a generic class declared in a function");
    print(bodies());
    assert(bodies() == "0 true false 3 1 true false later x 3 4", "what the bodies say of it");
    print("done.");
}
