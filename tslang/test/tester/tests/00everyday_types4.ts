// Everyday programs: each was refused, or gave something else with nothing said

// an inherited field declared again, of a narrower type (#1595)
interface Holder { a: string | number; b: string }
interface NumberHolder extends Holder { a: number }
interface TextHolder extends Holder { a: string }

function kindOf(h: Holder) {
    return typeof h.a;
}

function narrowedField() {
    const x: NumberHolder = { a: 1, b: "q" };
    x.a = 5;
    x.a += 1.5;
    assert(x.a * 2 == 13 && x.b == "q");
    const y: TextHolder = { a: "zz", b: "" };
    y.a += y.a.length;
    assert(y.a == "zz2" && y.a.length == 3);
    assert(kindOf(x) == "number" && kindOf(y) == "string");
    const { a, b } = y;
    assert(a == "zz2" && b == "");
}

// the texts of a template as written (#1617)
function raw(strings: TemplateStringsArray, ...values: any[]) {
    let text = strings.raw[0];
    for (let i = 0; i < values.length; i++) text += `<${values[i]}>` + strings.raw[i + 1];
    return text + "|" + strings.raw.length + strings.length;
}

function rawOf<T>(strings: TemplateStringsArray, ...values: T[]) {
    return strings.raw[0] + "_" + strings.raw[2] + strings.raw.length + values.length;
}

function cooked(strings: TemplateStringsArray) {
    return strings[0].length * 10 + strings.raw[0].length;
}

function rawTemplates() {
    assert(raw`C:\new\t${1 + 1}b\n` == "C:\\new\\t<2>b\\n|22");
    assert(raw`plain` == "plain|11");
    assert(rawOf`q\r${5}${6}` == "q\\r_32");
    assert(cooked`a\n` == 23);
}

// a returned arrow is of the type the function declares it returns
function getter(r: number | undefined): () => number {
    return () => r!;
}

// `keyof typeof` a constant object, and what it holds
const flags = { A: 1, B: 2 } as const;
type Flag = keyof typeof flags;
function flagOf(f: Flag): (typeof flags)[Flag] {
    return flags[f];
}

class Accessors {
    get b() { return 1; }
    set w(v: number) {}
    m() {}
}

interface User { id: number; email?: string }

// an optional function member never given (#1620)
interface Task { name: string; run?: (x: number) => number }
function optionalMember() {
    const p: Task = { name: "z" };
    assert(p.run === undefined && !p.run);
    const q: Task = { name: "y", run(x) { return x * 2; } };
    assert(q.run !== undefined);
    if (q.run) assert(q.run(4) == 8);
}

function main() {
    narrowedField();
    rawTemplates();
    assert(getter(3)() == 3);
    assert(flagOf("A") == 1 && flagOf("B") == 2);
    const c = new Accessors();
    assert("b" in c && "w" in c && "m" in c && !("z" in c));
    const us: User[] = [{ id: 1, email: "q" }];
    delete us[0].email;
    assert(us[0].email === undefined);
    us[0].email = "r" + us[0].id;
    assert(us[0].email !== undefined && us[0].email == "r1");
    us[0].email = undefined;
    assert(us[0].email === undefined && (us[0].email ?? "none") == "none");
    optionalMember();
    print("done.");
}

main();
