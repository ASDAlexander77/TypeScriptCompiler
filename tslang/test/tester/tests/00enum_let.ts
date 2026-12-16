// #1566: `let e = E.B` is of the type E, not of the number or the string E.B is
enum Dir { Up, Down }

enum Tone { Low = "low", High = "high" }

enum Flag { A = 1, B = 2, C = 4 }

enum Mixed { N = 1, S = "s" }

namespace Outer { export enum Inner { X, Y } }

let top = Outer.Inner.Y;

class Holder {
    dir = Dir.Up;
    set(d: Dir) { this.dir = d; }
}

function rank(t: Tone) {
    switch (t) {
        case Tone.Low: return 1;
        case Tone.High: return 2;
    }

    return 0;
}

function numbers() {
    const names: Record<Dir, string> = { [Dir.Up]: "up", [Dir.Down]: "down" };
    let d = Dir.Down;
    assert(names[d] == "down", "a key");
    d = Dir.Up;
    assert(names[d] == "up" && d == 0, "assigned");
    d++;
    assert(d == Dir.Down && d + 1 == 2, "counted");
    d = 7;
    assert(d == 7, "a number is one of a numeric enum's");
    const n: number = d;
    assert(n / 2 == 3.5, "to a number");

    let f = Flag.A;
    f |= Flag.C;
    assert(f == 5 && (f & Flag.C) !== 0 && (f & Flag.B) == 0, "flags");

    let steps = 0;
    for (let i = Dir.Up; i <= Dir.Down; i++) steps++;
    assert(steps == 2, "a loop");

    const h = new Holder();
    h.set(Dir.Down);
    let k = h.dir;
    assert(k == 1, "a field");

    assert(top == 1, "a module's");
    top = Outer.Inner.X;
    assert(top == 0, "a module's, assigned");

    let m = Mixed.N;
    assert(m == 1, "an enum of both kinds");
}

function strings() {
    let t = Tone.Low;
    assert(t.length == 3 && t + "!" == "low!" && `${t}` == "low", "a string's members");
    t = Tone.High;
    assert(rank(t) == 2 && t === "high" && typeof t == "string", "assigned");
    const u: Record<Tone, number> = { [Tone.Low]: 1.5, [Tone.High]: 2.5 };
    assert(u[t] == 2.5, "a key");

    const declared: Tone = t;
    assert(declared.length == 4, "a declared one's members");
}

function main() {
    numbers();
    strings();
    print("done.");
}
