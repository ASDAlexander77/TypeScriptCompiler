// An object without an optional method of an interface that is generic is an error at the object (one that is not generic may
// be left out, #1615).
interface D { a? (): number; b? <T>(x: T): T; }
function f(d: D) { return 1; }
function main() {
    f({ a() { return 5; } });
}
