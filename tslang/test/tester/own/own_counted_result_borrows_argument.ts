// -mm=own, TSLANG 239: a call's result borrows the arguments it says; `keep` returns its argument, so `k` borrows
// `pts`, which `tube.pts = []` frees before `k.x`: `pts` takes a reference of its own (TSLANG 219's rule), and prints 2.
@final class P { constructor(public x: number) {} keep(v: P): P { return v; } }
class Tube { pts: P[] = []; }
function f(tube: Tube): number { const pts = tube.pts; const t = new P(0.0); const k = t.keep(pts[0]); tube.pts = []; return k.x; }
function main() { const tb = new Tube(); tb.pts.push(new P(2.0)); print(f(tb)); }
