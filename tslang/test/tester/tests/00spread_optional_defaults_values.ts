// #1552 for fields that own nothing, under every memory model: -mm=own can't yet store a string or an array that is one
// of two (00spread_optional_defaults.ts), as it can't `{ n: o.name ?? "d" }`
interface Options { size?: number; on?: boolean }

function configure(options: Options) {
    const defaults = { size: 1, on: false };
    const r = { ...defaults, ...options };
    return r.on ? -r.size : r.size;
}

function literal(options: Options) {
    const r = { size: 1, ...options, on: true };
    return r.size;
}

function main() {
    assert(configure({}) == 1 && configure({ size: 5 }) == 5 && configure({ on: true }) == -1, "defaults");
    assert(configure({ size: 2.5, on: true }) == -2.5, "both given");
    assert(literal({}) == 1 && literal({ size: 0 }) == 0, "a literal's fields");
    print("done.");
}
