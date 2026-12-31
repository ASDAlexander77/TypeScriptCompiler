// await of a text, a list and an object in a branch, a loop's condition and step, a switch case (#2879)
class Box { constructor(public v: number) {} }
async function text(i: number): Promise<string> { return "s" + i; }
async function list(i: number): Promise<number[]> { return [i, i + 1]; }
async function box(i: number): Promise<Box> { return new Box(i); }
async function boom(i: number): Promise<string> { if (i % 2 == 0) throw 1; return "b" + i; }

async function branches(n: number): Promise<number> {
    let r: number = 0;
    for (let i = 0; i < n; i++) {
        const s = i > 2 ? await text(i) : "none";
        const l = i > 2 ? (await list(i))[1] : 0;
        const b = i < 2 ? new Box(100) : await box(i);
        r += s.length + l + b.v;
        if (i > 1 && (await text(i * 10)).length > 2) r += 1000;
        if (i < 1 || (await list(i))[0] == 3) r += 10000;
        const u: string | null = i > 2 ? null : "u";
        r += (u ?? await text(i)).length;
    }
    return r;
}

async function loops(): Promise<number> {
    let k = 0;
    while ((await text(k)).length < 3) k++;
    let j = 0;
    do { j++; } while ((await box(j)).v < 4);
    let r = 0;
    for (let i = 0; (await list(i))[0] < 6; i += (await list(1))[1]) r++;
    return k * 100 + j * 10 + r;
}

async function cases(n: number): Promise<string> {
    let r = "";
    for (let i = 0; i < n; i++) {
        switch (i % 3) {
            case 0: r += await text(i); break;
            case 1: r += i > 2 ? await text(i) : "-"; break;
            default: r += (await box(i)).v;
        }
    }
    return r;
}

async function throwing(n: number): Promise<string> {
    let r = "";
    for (let i = 0; i < n; i++) {
        try { r += i > 0 ? await boom(i) : "first"; } catch (e) { r += "!"; }
    }
    return r;
}

async function main() {
    assert(await branches(5) == 23241, "branches");
    assert(await loops() == 1043, "loops");
    assert(await cases(6) == "s0-2s3s45", "cases");
    assert(await throwing(4) == "firstb1!b3", "throwing");
    print("done.");
}
main();
