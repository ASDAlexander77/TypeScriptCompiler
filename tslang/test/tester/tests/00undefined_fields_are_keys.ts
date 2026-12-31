// A field of `T | undefined` that holds undefined is a key of its object, one declared `a?: T` that was not given is none (#2886)
interface Given { ga: number | undefined; b: number }
interface Maybe { ma?: number; b: number }
type GivenType = { gt: string | undefined; b: number };
type MaybeType = { mt?: string; b: number };
interface Wide { wa?: number; b: number; c: number }
type Texts = { [K in keyof Maybe]: string };
class Item { ia?: number; b: number = 1; m() { return 1; } }
class SubItem extends Item { d = 4; }

function keysOf<T extends object>(o: T): string {
    let all = "";
    for (const k in o) all += k + " ";
    return all;
}

function result(x: number) { return { ra: x > 5 ? x : undefined, b: x }; }

function main() {
    const g: Given = { ga: undefined, b: 1 };
    assert("ga" in g, "interface, given undefined");
    const m: Maybe = { b: 1 };
    assert(!("ma" in m) && "b" in m, "interface, not given");

    const gt: GivenType = { gt: undefined, b: 1 };
    assert("gt" in gt && keysOf(gt) == "gt b " && Object.keys(gt).length == 2, "type, given undefined");
    const cleared: GivenType = { gt: "x", b: 1 };
    cleared.gt = undefined;
    assert(keysOf(cleared) == "gt b ", "type, set to undefined");
    const mt: MaybeType = { b: 1 };
    assert(!("mt" in mt) && keysOf(mt) == "b " && Object.keys(mt).length == 1, "type, not given");

    const r = result(1);
    assert("ra" in r && keysOf(r) == "ra b ", "a literal's");
    const { b, ...rest } = r;
    assert(b == 1 && keysOf(rest) == "ra ", "the rest");
    assert(keysOf({ ...gt, z: 1 }) == "gt b z " && keysOf({ ...mt, z: 1 }) == "b z ", "spread");

    // a mapped type of a member that may be missing: it may be missing there too
    const texts: Texts = { b: "1" };
    assert(!("ma" in texts) && keysOf(texts) == "b ", "mapped to another type");
    // `Q["wa"]` is `number | undefined`: `Pick` made the member one that must be given (#2890)
    const picked: Pick<Wide, "wa" | "b"> = { b: 1 };
    assert(keysOf(picked) == "b " && picked.wa === undefined, "Pick");
    const less: Omit<Wide, "c"> = { b: 1 };
    assert(keysOf(less) == "b ", "Omit");
    let one: Wide["wa"] = undefined;
    assert(one === undefined, "an indexed access");
    one = 5;
    const all: Required<Wide> = { wa: one, b: 1, c: 2 };
    assert(all.wa + 1 == 6, "Required");

    // the rest of a class's object: its fields, those of its base too (#2891: a `.vtbl` among them)
    const { b: ib, ...restOfItem } = new Item();
    assert(ib == 1 && keysOf(restOfItem) == "ia ", "the rest of a class's object");
    const { d, ...restOfSub } = new SubItem();
    assert(d == 4 && restOfSub.b == 1 && keysOf(restOfSub) == "ia b ", "the rest of a subclass's");
    print("done.");
}
main();
