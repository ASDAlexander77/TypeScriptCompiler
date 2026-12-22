// #2079: under -mm=own `const [head, ...rows] = xs.map(f)` moves the rest out of the array the call made

class P {
    constructor(public n: number) {}
}

function main() {
    const lines = ["a,b", "c,d,e", "f"];
    const [header, ...rows] = lines.map(l => l.split(","));
    assert(header.length == 2 && header[0] == "a", "header");
    assert(rows.length == 2 && rows[0][2] == "e" && rows[1][0] == "f", "rows");

    const [p, q, ...others] = [1, 2, 3, 4].map(n => new P(n));
    assert(p.n == 1 && q.n == 2, "two names");
    assert(others.length == 2 && others[0].n == 3 && others[1].n == 4, "objects");

    const [...all] = lines.map(l => l.split(","));
    assert(all.length == 3 && all[1].length == 3, "the rest alone");

    const [first, second, ...none] = ["x"].map(l => l.split(","));
    assert(first[0] == "x" && second == undefined && none.length == 0, "fewer elements than names");

    const [one, ...numbers] = [1, 2, 3].map(n => n * 2);
    assert(one == 2 && numbers.length == 2 && numbers[1] == 6, "numbers");
    print("done.");
}
