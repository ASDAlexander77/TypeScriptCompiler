// -mm=own: `o.make` is assigned another function, and each call through the field runs the one it holds; what
// it returns is the caller's (object-literal references: was refused while own kept the literal a value).
class C {
    constructor(public x: number) {}
}

function main() {
    const o = {
        make(): C {
            return new C(1);
        },
    };
    o.make = function (): C {
        return new C(2);
    };
    let c = o.make();
    assert(c.x == 2);
    c = o.make();
    assert(c.x == 2);
    print("done.");
}
