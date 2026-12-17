// not own: no `any` is read by key there
// a null interface value in an `any` is null (#1742)
interface I {
    a: number;
}

type Holder = { v: I | null };

function kind(value: any): string {
    if (value === undefined) {
        return "undefined";
    }

    return value === null ? "null" : typeof value;
}

function main() {
    const i: I | null = null;
    const a: any = i;
    assert(kind(a) == "null", "null");
    assert(a == null, "null by ==");
    const full: I | null = { a: 1 };
    const b: any = full;
    assert(kind(b) == "interface", "not null");
    assert((<I>b).a == 1, "read back");

    const h: Holder = { v: null };
    const held: any = h;
    assert(kind(held.v) == "null" && kind(held["v"]) == "null", "a field");
    assert(kind(<any>h.v!) == "null", "its type does not say so");
    h.v = { a: 2 };
    const again: any = h;
    assert(kind(again.v) == "interface" && again.v.a == 2, "a field that is set");

    const list: any[] = [i, full];
    assert(kind(list[0]) == "null" && kind(list[1]) == "interface", "an array");
    const u: unknown = i;
    assert(u === null, "unknown");
    print("done.");
}
