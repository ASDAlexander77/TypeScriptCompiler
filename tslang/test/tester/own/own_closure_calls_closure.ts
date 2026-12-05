// -mm=own: a closure that calls another local closure (golden_line_cab's cabLimb, whose `cap` runs its `frame`,
// `ring` and `radiusAt`). Neither escapes, so each borrows what it captures - the outer one the inner closure too -
// and the frame keeps them all: `part` is used after both, and freed once.
class Part {
    p: number[] = [];
    vert(x: number): void { this.p.push(x); }
    count(): int { return this.p.length; }
}

function churn() {
    const junk: Part[] = [];
    for (let i = 0; i < 64; i++) {
        const c = new Part();
        c.vert(999.0);
        junk.push(c);
    }
}

function limb(radii: number[], seg: int): Part {
    const part = new Part();
    const rings: int[] = [];
    const u: number[] = [0.0, 0.0];
    const radiusAt = (t: number): number => radii[0] + t;
    const frame = (k: number): void => { u[0] = k; u[1] = -k; };
    const ring = (r: number): void => {
        const start = part.count();
        for (let j = 0; j <= seg; j++) part.vert(u[0] * r);
        rings.push(start);
    };
    const cap = (t: number): void => { frame(t); ring(radiusAt(t)); };
    cap(0.0);
    for (let i = 0; i <= 3; i++) {
        frame(i);
        ring(radiusAt(i));
    }
    cap(1.0);
    churn();
    assert(rings.length == 6);
    assert(u[0] == 1.0);
    return part;
}

function main() {
    const p = limb([1.0, 2.0], 4);
    churn();
    assert(p.count() == 30);
    assert(p.p[29] == 2.0);
    print("done.");
}
