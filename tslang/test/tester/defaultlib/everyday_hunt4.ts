// Everyday programs, compared with Node (4): each was refused, crashed, or gave something else

// Number.isNaN / Number.isFinite of an `any` check the type first (#1822)
function numberChecks() {
    const x: any = "x";
    const five: any = "5";
    assert(!Number.isNaN(x) && Number.isNaN(NaN) && !Number.isFinite(five) && Number.isFinite(5), "Number.isNaN of an any");
}

// a generic tuple parameter given an array literal (#1826)
function pair<T>(p: [T, T]): T {
    return p[1];
}

// reduce to a tuple, its type written (#1832)
function partition() {
    const [evens, odds] = [1, 2, 3, 4].reduce<[number[], number[]]>(
        (acc, n) => {
            (n % 2 == 0 ? acc[0] : acc[1]).push(n);
            return acc;
        },
        [[], []]);
    assert(evens.join() == "2,4" && odds.join() == "1,3", "reduce<[A, B]>");
}

// map(parseInt): a function with an optional integer parameter, given the index (#1827)
function mapParseInt() {
    assert(["1", "2"].map(parseFloat).join() == "1,2" && ["10", "10", "10"].map(parseInt)[0] == 10, "map(parseInt)");
}

// integer-like keys first, ascending (#1835)
function keyOrder() {
    const o = { b: 2, a: 1, 10: "x", 2: "y" };
    assert(Object.keys(o).join() == "2,10,b,a", "Object.keys order");
}

// fromEntries of pairs whose value is a union with an integer (#1836)
function fromEntriesOfUnion() {
    const o = { a: 1, c: true };
    const ks: ("a" | "c")[] = ["a", "c"];
    assert(JSON.stringify(Object.fromEntries(ks.map(k => [k, o[k]]))) == "{\"a\":1,\"c\":true}", "fromEntries");
}

// a class object where a number is expected: its valueOf (#1837)
class Money {
    constructor(private cents: number) {}
    valueOf() {
        return this.cents;
    }
}

// new C() given to an I<X> C implements as I<T> (#1839)
interface Repo<T extends { id: number }> {
    add(x: T): void;
    get(id: number): T | undefined;
    all(): T[];
}

class MemRepo<T extends { id: number }> implements Repo<T> {
    private m = new Map<number, T>();
    add(x: T) {
        this.m.set(x.id, x);
    }
    get(id: number) {
        return this.m.get(id);
    }
    all() {
        return [...this.m.values()];
    }
}

function repo() {
    const r: Repo<{ id: number; t: string }> = new MemRepo();
    r.add({ id: 2, t: "b" });
    r.add({ id: 1, t: "a" });
    assert(r.get(1)?.t == "a" && r.get(9)?.t === undefined && r.all().map(x => x.t).join() == "b,a", "Repo<X>");
}

// an any[] given as a number[] (#1840)
function anyArray() {
    const xs: any[] = [1, 2];
    const ns: number[] = xs;
    assert(ns[0] + ns[1] == 3, "any[] as number[]");
}

// JSON.stringify of a function in a union (#1829); fromEntries of pairs of mixed values (#1836); Array.from of a generic
// generator given an arrow (#1838); concat of a value that is an array or not
function* mapGen<T, U>(it: Iterable<T>, f: (x: T) => U) {
    for (const x of it) {
        yield f(x);
    }
}

function mixedValues() {
    assert(JSON.stringify([1, () => 1]) == "[1,null]", "a function in an array");
    assert(JSON.stringify(Object.fromEntries([["a", 1], ["c", true]])) == "{\"a\":1,\"c\":true}", "mixed pairs");
    assert(Array.from(mapGen([1, 2], c => c * 2)).join() == "2,4", "Array.from of a generator");
    const v: number | number[] = [2, 3];
    const a: any = [1];
    assert(JSON.stringify(a.concat(v)) == "[1,2,3]", "concat of a union");
    const nested: any[] = [1, [2, 3]];
    assert(JSON.stringify(nested.reduce((acc, x) => acc.concat(x), [])) == "[1,2,3]", "concat of an any");
}

// a type predicate to an intersection that makes an optional member required (#1833)
interface Contact { id: number; email?: string }
function withEmail() {
    const contacts: Contact[] = [{ id: 1 }, { id: 2, email: "b@x" }];
    const found = contacts.filter((c): c is Contact & { email: string } => !!c.email);
    assert(found.map(c => c.email.toUpperCase()).join() == "B@X", "predicate to an intersection");
}

// timers run after main returns, in time order (#1824)
let timerTrace = "";
function timers() {
    setTimeout(() => {
        timerTrace += "b";
        if (timerTrace == "acb") {
            print("done.");
        } else {
            print("timers out of order: " + timerTrace);
        }
    }, 20);
    setTimeout(() => {
        timerTrace += "a";
    });
    let n = 0;
    const id = setInterval(() => {
        n++;
        if (n == 2) {
            clearInterval(id);
            timerTrace += "c";
        }
    }, 3);
    const never = setTimeout(() => {
        timerTrace += "x";
    }, 1);
    clearTimeout(never);
}

function main() {
    numberChecks();
    assert(pair([1, 2]) == 2, "[T, T]");
    partition();
    mapParseInt();
    keyOrder();
    fromEntriesOfUnion();
    const m = new Money(330);
    assert(+m == 330 && m * 2 == 660 && (m as any) > 300, "valueOf");
    repo();
    anyArray();
    mixedValues();
    withEmail();
    timers();
    assert(timerTrace == "", "no timer before main returns");
}
