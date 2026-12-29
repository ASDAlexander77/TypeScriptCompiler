// A field a test narrowed is checked again only where other code has run since (#2678): a loop that calls nothing has no check
// (its IR is looked at: test-narrowed-no-check-ir)
class P { x = 1; y = 2; }
class O { p: P | null = new P(); n: number | string = 3; m?: number = 4; }

export function noCall(o: O, count: int): number {
    let sum = 0.5;
    if (o.p !== null && typeof o.n === "number" && o.m !== undefined) {
        for (let i = 0; i < count; i++) { sum += o.p.x; sum += o.p.y; sum += o.n; sum += o.m; }
    }
    return sum;
}

function main() {
    assert(noCall(new O(), 3) == 30.5);
    print("done.");
}
