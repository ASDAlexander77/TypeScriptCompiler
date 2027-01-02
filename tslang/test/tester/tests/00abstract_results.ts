// what an override of an abstract method or getter returns is its caller's, given back by it (#3118)
class P { s: string; constructor(i: number) { this.s = "p" + i; } }
abstract class M {
    k = 0;
    abstract text(i: number): string;
    abstract list(i: number): string[];
    abstract made(i: number): { u: string[] };
    abstract instance(i: number): P;
    abstract get read(): { u: string[] };
    total(i: number): number { return this.list(i).length + this.text(i).length; }
}
class A extends M {
    text(i: number): string { return "a" + i; }
    list(i: number): string[] { return ["a" + i]; }
    made(i: number): { u: string[] } { return { u: ["a" + i] }; }
    instance(i: number): P { return new P(i); }
    get read() { return { u: ["a" + this.k++] }; }
}
class B extends M {
    text(i: number): string { return "bb" + i; }
    list(i: number): string[] { return ["b" + i, "c" + i]; }
    made(i: number): { u: string[] } { return { u: ["b" + i, "c" + i] }; }
    instance(i: number): P { return new P(i * 10); }
    get read() { return { u: ["b" + this.k++, "c"] }; }
}
abstract class Of<T> { abstract m(i: number): T[]; }
class Texts extends Of<string> { m(i: number): string[] { return ["t" + i]; } }

const all: M[] = [new A(), new B()];
// a function value, called next to an abstract class: an error under -mm=own
const makers = [(i: number) => ["p" + i], (i: number) => ["q" + i, "r"]];
const texts: Of<string>[] = [new Texts()];

function main() {
    let said = "";
    for (let i = 0; i < 4; i++) {
        const m = all[i % 2];
        const made = m.made(i);
        said += made.u[0] + m.text(i) + m.instance(i).s + m.read.u[0] + m.total(i) + " ";
        const list = makers[i % 2](i);
        said += list[0] + list.length + texts[0].m(i)[0] + " ";
    }
    print(said);
    assert(said == "a0a0p0a03 p01t0 b1bb1p10b05 q12t1 a2a2p2a13 p21t2 b3bb3p30b15 q32t3 ", said);
}

main();
print("done.");
