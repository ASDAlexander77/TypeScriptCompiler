// #1552: `{ ...defaults, ...options }`: an option that is not given keeps the default
interface Options { size?: number; name?: string; on?: boolean; items?: number[] }

type Shape = { a: number; b?: string };

function configure(options: Options = {}) {
    const defaults = { size: 1, name: "x" + "", on: false, items: [1] };
    const r = { ...defaults, ...options };
    return `${r.size}${r.name}${r.on}${r.items.length}`;
}

function literal(options: Options) {
    const r = { size: 1, name: "n", ...options, on: true };
    return `${r.size}${r.name}${r.on}`;
}

function shape(s: Shape) {
    const r = { b: "default", ...s };
    return r.b.length + r.a;
}

function twice(x: Options, y: Options) {
    const r = { ...x, ...y };
    return `${r.size === undefined}${r.name ?? "none"}`;
}

function main() {
    assert(configure() == "1xfalse1", "nothing given");
    assert(configure({ size: 5 }) == "5xfalse1", "a number");
    assert(configure({ name: "y" + "z", on: true }) == "1yztrue1", "a string and a boolean");
    assert(configure({ items: [1, 2, 3] }) == "1xfalse3", "an array");

    assert(literal({}) == "1ntrue" && literal({ size: 0, name: "", on: false }) == "0true", "a literal's fields");
    assert(shape({ a: 1 }) == 8 && shape({ a: 1, b: "q" }) == 2, "an object type");

    assert(twice({ size: 1 }, {}) == "falsenone" && twice({}, { name: "m" }) == "truem", "both optional");
    assert(twice({ name: "a" }, {}) == "truea", "the first one's");

    print("done.");
}
