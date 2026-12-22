// `+`, `+=` and `++` of a generator's local of a union, which an assignment does not narrow there (#2109)
function* t(k: number, s: string): Generator<string> {
    let x: number | string = "init";
    x = k;
    yield "";
    x += 1;
    yield "" + x;
    x++;
    yield "" + x;
    x = s;
    x = x + 1;
    yield "" + x;
}

class A {
    v: number | string = 1;
    go() {
        if (typeof this.v === "number") {
            this.v += 2;
            this.v++;
        }
        return this.v;
    }
}

function main() {
    let got = "";
    for (const v of t(1, "s")) got += v + ";";
    assert(got == ";2;3;s1;", "sums by what the union holds");
    assert(new A().go() == 4, "a narrowed field");
    print("done.");
}

main();
