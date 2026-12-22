// #2402: a class from another module: its allocator, declared here, returns a block its caller owns
import './export_class'

function use(f: () => string): number {
    return f().length;
}

function main() {
    for (let i = 0; i < 10; i++) assert(use(() => "ab" + i) == 3);
    const t = new Tag("x" + 1);
    assert(t.upper() == "x1!");
    print("done.");
}
