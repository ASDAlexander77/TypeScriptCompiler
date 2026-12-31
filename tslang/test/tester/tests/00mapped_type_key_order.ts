// the fields of a mapped type are in the order its keys were written in, not sorted (#2824): `for...in` of a value goes over
// them so. Under -mm=own such a type is an object as any other is: what is written to one is not lost (#2825)
type Switch = "on" | "off";
type Level = "low" | "high" | "mid";

function keysOf<T>(o: T) {
    let text = "";
    for (const k in o) {
        text += k + ",";
    }

    return text;
}

const label: Record<Switch, string> = { on: "On", off: "Off" };
assert(keysOf(label) == "on,off,", "Record of an alias");
const inPlace: Record<"z" | "b" | "m", number> = { z: 1, b: 2, m: 3 };
assert(keysOf(inPlace) == "z,b,m,", "Record of a union written in place");
const more: Record<Level | Switch, number> = { low: 1, high: 2, mid: 3, on: 4, off: 5 };
assert(keysOf(more) == "low,high,mid,on,off,", "a union of two aliases");
const other: Record<"off" | "on", number> = { off: 1, on: 2 };
assert(other.off == 1 && other.on == 2, "the same union spelled the other way round");

type Point = {
    zeta: number;
    alpha: string;
    mid: boolean;
};

const part: Partial<Point> = { zeta: 1, alpha: "a", mid: true };
assert(keysOf(part) == "zeta,alpha,mid,", "Partial");
const picked: Pick<Point, "zeta" | "alpha"> = { zeta: 1, alpha: "a" };
assert(keysOf(picked) == "zeta,alpha,", "Pick");
const left: Omit<Point, "alpha"> = { zeta: 1, mid: true };
assert(keysOf(left) == "zeta,mid,", "Omit");
const without: Record<Exclude<Level, "high">, number> = { low: 1, mid: 2 };
assert(keysOf(without) == "low,mid,", "Exclude");
const texts: Record<`${Switch}_${"y" | "b"}`, number> = { on_y: 1, on_b: 2, off_y: 3, off_b: 4 };
assert(keysOf(texts) == "on_y,on_b,off_y,off_b,", "a template");

type Count = Record<Switch, number>;

function up(c: Count, k: Switch) {
    c[k]++;
    c.on += 10;
}

function counted(keys: Switch[]) {
    const c: Count = { on: 0, off: 0 };
    keys.forEach(k => { c[k]++; });
    const add = () => { c.off += 100; };
    add();
    return c;
}

function put(k: Switch) {
    const c: Count = { on: 0, off: 0 };
    c[k] = 5;
    return c;
}

function clear(p: Partial<Point>) {
    p.zeta = 0;
}

function main() {
    const c: Count = { on: 1, off: 1 };
    up(c, "off");
    assert(c.on == 11 && c.off == 2, "written by a function");
    const d = counted(["on", "off", "on"]);
    assert(d.on == 2 && d.off == 101, "written by closures");
    assert(put("on").on == 5 && put("off").off == 5 && put("off").on == 0, "written by a key and returned");
    const p: Partial<Point> = { zeta: 9, alpha: "b" + c.on, mid: false };
    clear(p);
    assert(p.zeta === 0 && p.alpha === "b11", "a Partial written by a function");
    print("done.");
}
