// `o["name"]` reaches a private or protected member, as in TypeScript (#1739)
class Base {
    private hidden = 1;
    protected kept = "k";
    private static count = 7;

    private twice(n: number) {
        return n * 2;
    }

    private get half() {
        return this.hidden / 2;
    }

    private set half(v: number) {
        this.hidden = v * 2;
    }
}

class Derived extends Base {
    constructor(private own: string) {
        super();
    }
}

class Box<T> {
    constructor(private value: T) {
    }
}

function keysAndValues<T>(o: T): string {
    let s = "";
    for (const k in o) {
        s += k + "=" + o[k] + ";";
    }

    return s;
}

function maybe(give: boolean): Derived | undefined {
    return give ? new Derived("m") : undefined;
}

function main() {
    const b = new Base();
    assert(b["hidden"] == 1 && b["kept"] == "k", "fields");
    b["hidden"] = 4;
    b["hidden"]++;
    assert(b["hidden"] == 5, "written");
    assert(b["twice"](4) == 8, "method");
    assert(b["half"] == 2.5, "getter");
    b["half"] = 10;
    assert(b["hidden"] == 20, "setter");
    assert(Base["count"] == 7, "static");

    const d = new Derived("o");
    assert(d["own"] == "o" && d["hidden"] == 1 && d["kept"] == "k", "of the base");
    assert(d["twice"](3) == 6 && d["half"] == 0.5, "the base's method and getter");

    const key = "own";
    assert(d[key] == "o", "a constant key");
    assert(new Box<number>(3)["value"] == 3, "generic");
    assert(maybe(true)?.["own"] == "m" && maybe(false)?.["own"] === undefined, "optional chain");
    print(keysAndValues(new Base()));
    assert(keysAndValues(new Box<string>("v")) == "value=v;", "for...in");
    print("done.");
}
