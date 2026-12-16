// #1536: a method whose rest parameter begins at another parameter than its base's, or its interface's
class Base {
    on(...r: any[]): number { return r.length; }
    log(level: number, tag: string, ...r: number[]): string { return `${level}${tag}${r.length}`; }
}

class More extends Base {
    on(a: any, ...r: any[]): number { return a == "q" ? 100 + r.length : -1; }
    log(...r: any[]): string { return `${r[0]}${r[1]}${r.length}`; }
}

class Optional extends Base {
    on(a?: any, b?: any, ...r: any[]): number { return (a === undefined ? 0 : 1) + (b === undefined ? 0 : 10) + r.length * 100; }
}

interface Sink {
    put(...r: number[]): number;
    at(where: number, ...r: number[]): number;
}

class Sum implements Sink {
    put(first: number, ...r: number[]): number {
        let s = first * 100;
        for (const x of r) s += x;
        return s;
    }

    at(...r: number[]): number {
        let s: number = 0;
        for (const x of r) s = s * 10 + x;
        return s;
    }
}

function main() {
    const m: Base = new More();
    assert(m.on("q", 1.5) == 101 && m.on("q") == 100 && m.on("q", 1, 2, 3) == 103, "a parameter more");
    assert(m.log(7, "t", 1, 2) == "7t4" && m.log(7, "t") == "7t2", "two parameters fewer");
    const o: Base = new Optional();
    assert(o.on() == 0 && o.on(1) == 1 && o.on(1, 2) == 11 && o.on(1, 2, 3, 4) == 211, "optional ones");
    assert(new Base().on(1, 2) == 2 && new More().on("q", 1) == 101, "called as they are");

    const s: Sink = new Sum();
    assert(s.put(1, 2, 3) == 105 && s.put(4) == 400, "an interface's");
    assert(s.at(1, 2, 3) == 123 && s.at(5) == 5, "an interface's, fewer");
    print("done.");
}
