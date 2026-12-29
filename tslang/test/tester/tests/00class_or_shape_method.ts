// A function read through a union of a class and a shape: of the one the value is, told by its tag (#2707)
class Worker {
    n = 4;
    run() { return "W" + this.n; }
    add(x: number) { return this.n + x; }
}

class Special extends Worker {
    run() { return "S" + this.n; }
}

type Either = Worker | { run: () => number, add: (x: number) => string };

function text(o: Either) {
    const run = o.run;
    return o.run() + "," + o.add(1);
}

function main() {
    const n = 9.5;
    assert(text(new Worker()) == "W4,5");
    assert(text(new Special()) == "S4,5");
    assert(text({ run: () => n, add: x => "a" + x }) == "9.5,a1");
    let s = "";
    const all: Either[] = [new Special(), { run: () => 1, add: x => "b" + x }, new Worker()];
    for (const o of all) s += o instanceof Worker ? o.run() + "!" : o.run() + o.add(2);
    assert(s == "S4!1b2W4!");
    print("done.");
}
