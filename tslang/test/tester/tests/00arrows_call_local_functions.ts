// an arrow that declares its result and calls a local function which reads variables around it (#3070), and the default of a
// switch every member of an enum has a case in (#3073)
enum Op { A, B }
function named(op: Op) { switch (op) { case Op.A: return "a"; case Op.B: return "b"; default: return `op ${Op[op]}`; } }
function first(q: number) { function t() { return q; } const e = (): number => t(); return e(); }
function later(q: number) { const e = (): number => t(1); function t(o: number) { return q + o; } return e(); }
function pattern(q: number) { const e = (): number => t([1]); function t([x]: number[]) { return q + x; } return e(); }
function object(q: number) { const e = (): number => t({ x: 1 }); function t({ x }: { x: number }) { return q + x; } return e(); }
function expression(q: number) { const e = function (): number { return t(1); }; function t(o: number) { return q + o; } return e(); }
function block(q: number) { let sum = 0; { const e = (): number => t(); sum += e(); } function t() { return q; } return sum; }
function given(q: number) { const e = (a: number): number => t(a); function t(o: number) { return q + o; } return e(1); }
function through(q: number) { const e = (): number => a(); function a() { return b() + 1; } function b() { return q; } return e(); }
class S { static k = 7; static f() { const e = () => t(); function t() { return S.k; } return e(); } }
function main() {
    assert(named(Op.A) == "a" && named(Op.B) == "b", "enum");
    assert(first(4) == 4 && later(4) == 5 && pattern(4) == 5 && object(4) == 5, "declared before and after");
    assert(expression(4) == 5 && block(4) == 4 && given(4) == 5 && through(4) == 5, "forms");
    assert(S.f() == 7, "static");
    print("done.");
}
main();
