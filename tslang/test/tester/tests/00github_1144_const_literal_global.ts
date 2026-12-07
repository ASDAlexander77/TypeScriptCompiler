// GitHub #1144 item 1: a module-level `const` object literal of constants, no type annotation, whose fields a
// function writes was a read-only constant global: the write faulted (no --opt) or was lost (--opt, JIT).
// tsc: `const` fixes the binding only; the object's fields stay writable.

const r1 = { a: 0 };
const r2: { a: number } = { a: 0 };
let r3 = { a: 0 };

const nested = { pos: { x: 1, y: 2 }, name: "n" };
const counters = { hits: 0, misses: 0 };
const untouched = { k: 5, s: "s" };

function work(): void {
    r1.a = 1;
    r2.a = 2;
    r3.a = 3;
}

function moveRight(): void {
    nested.pos.x += 10;
    nested.name = "moved";
}

function hit(): void {
    counters.hits++;
    ++counters.misses;
}

// (no code at the top of the module: with some, the globals are declared in the module's function, where a
// written literal was already stored)
function main() {
    assert(r1.a == 0, "before the write");
    work();
    assert(r1.a == 1 && r2.a == 2 && r3.a == 3, "written in a function");
    moveRight();
    assert(nested.pos.x == 11 && nested.pos.y == 2 && nested.name == "moved", "nested literal written");
    hit();
    hit();
    assert(counters.hits == 2 && counters.misses == 2, "++ on fields");
    assert(untouched.k == 5 && untouched.s == "s", "a literal nobody writes");
    print("done.");
}
