// what a getter gives an interface's property is used as a field's value is (#3120, #3125, #3126)
interface I {
    m: [string, number];
    k: [[string, number], string[]];
    l: string[];
    n: number[];
    readonly make: () => string;
    c: number;
}

class Made implements I {
    c = 0;
    names = ["y" + 1];
    list = ["a" + 1];
    numbers = [3, 1, 2];
    get m(): [string, number] { this.c++; return ["a" + this.c, 5]; }
    get k(): [[string, number], string[]] { return [["n" + 1, 7], this.names]; }
    get l(): string[] { this.c++; return this.list; }
    set l(v: string[]) { this.list = v; }
    get n(): number[] { return this.numbers; }
    get make(): () => string { return () => "f" + 1; }
}

class Held implements I {
    c = 0;
    m: [string, number] = ["a" + 1, 5];
    k: [[string, number], string[]] = [["n" + 1, 7], ["y" + 1]];
    l = ["a" + 1];
    n = [3, 1, 2];
    make = () => "f" + 1;
}

function elements(x: I) {
    assert(x.m[1] === 5 && x.m[0].length === 2 && x.m.length === 2);
    const [s, n] = x.m;
    assert(s.length === 2 && n === 5);
    const [[a, b], [c]] = x.k;
    assert(a === "n1" && b === 7 && c === "y1");
    assert(x.k[0][0] === "n1" && x.k[1][0] === "y1");
    x.k[1].push("z" + 1);
    assert(x.k[1].length === 2 && x.k[1][1] === "z1");
    assert(x.make() === "f1");
}

function lists(x: I) {
    x.l.push("b" + 1);
    x.l.push("c" + 1);
    assert(x.l.length === 3 && x.l.pop() === "c1" && x.l.shift() === "a1" && x.l.length === 1);
    x.l = ["s" + 1, "u" + 1];
    assert(x.l.pop() === "u1" && x.l[0] === "s1");
    x.l[0] = "q" + 1;
    x.l[0] += "r";
    assert(x.l[0] === "q1r");
    assert(x.n.shift() === 3 && x.n.length === 2);
    x.n.splice(0, 1);
    x.n.unshift(9);
    assert(x.n.length === 2 && x.n[0] === 9 && x.n[1] === 2);
    x.n.length = 1;
    x.n[0]++;
    assert(x.n.length === 1 && x.n[0] === 10);
}

function writes() {
    const h: I = new Held();
    h.m[1] = 9;
    h.m[1]++;
    h.m[0] = "w" + 1;
    assert(h.m[1] === 10 && h.m[0] === "w1");
}

function callsOnce() {
    const x: I = new Made();
    for (const q of x.l) { }
    assert(x.c === 1);
    for (const k in x.l) { }
    assert(x.c === 2);
    x.l[0] = "z";
    assert(x.c === 3);
    for (const q of x.m) { }
    assert(x.c === 4);
    x.l.push("v");
    assert(x.c === 5);
}

interface Maybe { l?: string[] }

class Given implements Maybe {
    s = ["a" + 1];
    get l(): string[] { return this.s; }
}

function optional() {
    const x: Maybe = new Given();
    x.l!.push("b" + 1);
    x.l?.push("c" + 1);
    assert(x.l!.length === 3);
}

function main() {
    for (let i = 0; i < 3; i++) {
        elements(new Made());
        elements(new Held());
        lists(new Made());
        lists(new Held());
        writes();
        callsOnce();
        optional();
    }

    print("done.");
}
