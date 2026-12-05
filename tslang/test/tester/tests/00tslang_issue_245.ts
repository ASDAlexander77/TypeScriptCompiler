// TSLANG 245: under -mm=own a local bound to a ternary whose two branches are borrowed method results
// (`c ? terrain.tunnelSpan(0) : terrain.bridgeSpan(0)`) was refused as if it were stored: "a value that borrows the
// result of 'Terrain.tunnelSpan' cannot be stored, returned or captured". Each branch alone was accepted. rc's release
// of the merge is its bookkeeping, as one of a single borrowing call is.

class Span {
    a = 1.0;
    b = 2.0;
}

@final
class Terrain {
    private t: Span = new Span();
    private r: Span = new Span();

    constructor() {
        this.r.a = 10.0;
        this.r.b = 20.0;
    }

    tunnelSpan(i: int): Span {
        return this.t;
    }

    bridgeSpan(i: int): Span {
        return this.r;
    }
}

function first(terrain: Terrain, tunnel: boolean): number {
    const f = tunnel ? terrain.tunnelSpan(0) : terrain.bridgeSpan(0);
    const churn = new Span();
    churn.a = 100.0;
    return f.a + f.b;
}

function inLoop(terrain: Terrain): number {
    let s = 0.0;
    for (let i = 0; i < 4; i++) {
        const f = i % 2 == 0 ? terrain.tunnelSpan(i) : terrain.bridgeSpan(i);
        const churn = new Span();
        churn.b = 100.0;
        s += f.a;
    }

    return s;
}

function main() {
    const terrain = new Terrain();
    const x = first(terrain, true);
    const y = first(terrain, false);
    const z = inLoop(terrain);
    print(x, y, z);
    assert(x == 3 && y == 30 && z == 22);
    print("done.");
}
