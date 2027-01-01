// An object given to a union by what its literal fields say they are (#3034), a function of fixed parameters to a union with one of a rest
// parameter (#3035), and a choice of two objects to a union of interfaces (#3039)
function same(name: string, got: string, expected: string) {
    if (got != expected) { print(name, got, expected); throw "failed"; }
}

type Instr = { op: "push"; value: number } | { op: "add" | "sub" };
const word: string = "sub";
const one: Instr = { op: word as "add" };
const list: Instr[] = [];
list.push({ op: word as "add" });
list.push({ op: "push", value: 3 });
let pushed = 0;
for (const i of list) if (i.op === "push") pushed += i.value;
same("instr", one.op + list[0].op + pushed, "subsub3");

type Value = number | boolean | ((...a: Value[]) => Value);
const less: Value = (a, b) => (a as number) < (b as number);
same("less", typeof less === "function" ? `${less(1, 2)} ${less(2, 1)}` : "-", "true false");
function call(v: Value, a: number, b: number): string { return typeof v === "function" ? `${v(a, b)}` : "-"; }
same("call", call((a, b) => (a as number) * (b as number), 4, 2) + call(5, 1, 1), "8-");

interface Link { href: string }
interface Input { type: string }
function make(c: boolean): Link | Input { return c ? { href: "h" } : { type: "t" }; }
same("make", `${"href" in make(true)} ${"href" in make(false)}`, "true false");
print("done.");
