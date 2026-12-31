// #2853: the callee of a method call fails in a function whose captures are looked for: its arguments are made after it
class A { x = 1; }
interface I { y: string }
class B { m(s: string): number { return s.length; } }
function g(i: I): B { return new B(); }
const k = () => { const b = g(new A()).m("z") + 1; print("z" + b); };
async function f() { print(g(new A()).m("a" + "b")); }
function main() { k(); f(); }
