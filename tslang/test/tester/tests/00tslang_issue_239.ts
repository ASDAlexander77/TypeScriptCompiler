// TSLANG 239: under -mm=own `const pts = tube.pts; t.copy(pts[0]);`, of a `copy` returning `this`, was refused:
// "'pts' borrows 'tube.pts' and cannot be stored". The result borrows `t` only; what is given as another argument is
// not in it.

@final class P {
    constructor(public x: number) {}

    copy(v: P): this {
        this.x = v.x;
        return this;
    }
}

class Tube {
    pts: P[] = [];
}

function f(tube: Tube): number {
    const pts = tube.pts;
    const t = new P(0.0);
    t.copy(pts[0]);
    const churn = new P(100.0);
    return t.copy(pts[1]).x + t.x + churn.x;
}

function main() {
    const tb = new Tube();
    tb.pts.push(new P(2.0));
    tb.pts.push(new P(3.0));
    const r = f(tb);
    print(r, tb.pts.length, tb.pts[0].x);
    assert(r == 106 && tb.pts.length == 2 && tb.pts[0].x == 2);
    print("done.");
}
