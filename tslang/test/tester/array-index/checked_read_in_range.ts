// --check-reads: what reads inside the array, or only stores, goes on as without it
class P { constructor(public x: number, public name: string) { } }

function grow(): string {
    const a: number[] = [];
    a[0] = 1;
    a[a.length] = 2;            // a store at the end grows the array
    a[3] = 4;
    a[1] += 10;
    a[2]++;
    let s = "";
    for (let i = 0; i < a.length; i++) s += a[i] + ",";
    return s;
}

// (the texts as written are kept past the end of the strings' array)
function raw(strings: TemplateStringsArray, ...values: any[]) {
    return strings.raw[0] + values[0] + strings.raw[1];
}

function main() {
    assert(grow() == "1,12,1,4,");

    const ps: P[] = [new P(1, "a"), new P(2, "b")];
    ps[ps.length] = new P(3, "c");
    let sum = 0;
    for (const p of ps) sum += p.x;
    assert(sum == 6);
    [ps[0], ps[2]] = [ps[2], ps[0]];
    assert(ps[0].name + ps[1].name + ps[2].name == "cba");

    const m: number[][] = [[1, 2], [3, 4]];
    m[1][2] = 5;
    assert(m[1][2] == 5 && m[0][1] == 2);

    const [p, q] = [7, 8];
    assert(p + q == 15);

    const none: string[] = [];
    let k = 0;
    while (k < none.length && none[k] != "x") k++;
    assert(k == 0);
    assert(raw`q\r${5}\n` == "q\\r5\\n");
    print("done.");
}
