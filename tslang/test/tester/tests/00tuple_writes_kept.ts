// Writes to a tuple's elements that nothing else misses stay allowed (#2395): the tuple is the holder's own, or the place
// it came out of is not used again.
type T = [number, string];

class Mover {
    at: [number, number] = [0, 0];
    constructor(at?: [number, number]) {
        if (at) this.at = at;
    }
    step() {
        this.at[0] = this.at[0] + 1;
        this.at[1]++;
    }
}

class Keeper {
    constructor(public f: T) {}
    first(t: T) { t[0] += 1; return t[0]; }
}

function build(n: number): T {
    const t: T = [0, ""];
    for (let i = 0; i < n; i++) {
        t[0] += i;
        t[1] += i;
    }

    return t;
}

function fold(a: number[], f: (acc: T, x: number) => T, init: T): T {
    let acc = init;
    for (let i = 0; i < a.length; i++) {
        acc = f(acc, a[i]);
    }

    return acc;
}

function main() {
    const own: T = [1, "t"];
    own[0] = 2.5;
    own[0]++;
    assert(own[0] == 3.5);

    const inObject = { f: [1, "t"] as T };
    inObject.f[0] = 2.5;
    assert(inObject.f[0] == 2.5);

    const inArray: T[] = [[1, "t"], [2, "u"]];
    inArray[0][0] = 2.5;
    assert(inArray[0][0] == 2.5 && inArray[1][0] == 2);

    const nested: [T, number] = [[1, "t"], 3];
    nested[0][0] = 2.5;
    assert(nested[0][0] == 2.5);

    const copied: T = [...own];
    copied[0] = 9;
    assert(copied[0] == 9 && own[0] == 3.5);

    const built = build(3);
    assert(built[0] == 3 && built[1] == "012");

    let made = build(2);
    made[0] = 7;
    assert(made[0] == 7);

    const folded = fold([1, 2, 3], (acc, x) => { acc[0] += x; acc[1] += x; return acc; }, [0, ""]);
    assert(folded[0] == 6 && folded[1] == "123");

    let now: T = [0, ""];
    let before: T = now;
    for (let i = 0; i < 3; i++) {
        before = now;
        now = [now[0] + 1, "z"];
        now[1] = "q";
    }

    assert(now[0] == 3 && before[0] == 2);

    const pushed: T[] = [];
    for (let i = 0; i < 2; i++) {
        const t: T = [i, "t"];
        t[0] += 1;
        pushed.push(t);
    }

    pushed[1][0] += 5;
    assert(pushed[0][0] == 1 && pushed[1][0] == 7);

    const keeper = new Keeper([1, "a"]);
    keeper.f[0] += 1;
    assert(keeper.f[0] == 2 && keeper.first([4, "b"]) == 5);

    // an object in an array: its tuple is its own
    const movers: Mover[] = [new Mover(), new Mover([5, 6])];
    movers[0].step();
    movers[1].at[1] = 9;
    for (const m of movers) m.at[0] += 10;
    assert(movers[0].at[0] == 11 && movers[0].at[1] == 1 && movers[1].at[0] == 15 && movers[1].at[1] == 9);

    const rows: Mover[][] = [[new Mover()]];
    rows[0][0].step();
    assert(rows[0][0].at[0] == 1);

    // what a const holds, given away and not used again; read before, or read in another element
    const given = build(1);
    assert(given[0] == 0);
    const taken: T[] = [given];
    taken[0][0] = 4;
    assert(taken[0][0] == 4);

    const seen = build(2);
    const read = () => seen[0];
    assert(read() == 1 && seen[1] == "01");

    print("done.");
}
