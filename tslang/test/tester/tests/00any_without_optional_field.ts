// An object held as `any`, without the `any` field its type may leave out (#2753)
let got = "";
function put(text: string) { got += text + ";"; }

type T = { v: number; l?: any; r?: any };
function g(x: T | undefined) { if (!x) return 0; return x.v + (x.l ? 1 : 0); }
function sum(t: T | undefined): number { if (!t) return 0; return sum(t.l) + t.v + sum(t.r); }

function main() {
    const o: T = { v: 1 };
    const y: any = { v: 5 };
    const z: any = { v: 6, l: 1 };
    put(`${g(o)} ${g(y)} ${g(z)} ${g(o.l)}`);
    put(`${sum({ v: 4, l: { v: 2, l: { v: 1 }, r: { v: 3 } }, r: { v: 6 } })}`);
    assert(got == "1 5 7 0;16;", got);
    print("done.");
}

main();
