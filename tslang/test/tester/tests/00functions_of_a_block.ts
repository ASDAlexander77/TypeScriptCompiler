// Functions of a block that name each other: `const` arrows, function expressions and declarations, in a function and in the
// module's code (#2687)
let failed = 0;

function check(name: string, actual: string, expected: string) {
    if (actual != expected) {
        failed++;
        print(name, "is", actual, "expected", expected);
    }
}

function inFunction(k: number) {
    let out = "";
    if (k > 0) {
        const a: (x: number) => string = x => x ? b(x - 1) + "a" : ".";
        const b: (x: number) => string = x => x ? a(x - 1) + "b" : ",";
        out += a(k) + b(k) + " ";
    }
    switch (k) {
        case 3: {
            const even = function (x: number): boolean { return x == 0 ? true : odd(x - 1); };
            const odd = function (x: number): boolean { return x == 0 ? false : even(x - 1); };
            out += even(k) ? "even " : "odd ";
        }
    }
    try {
        const p = (x: number): number => x ? q(x - 1) + k : 0;
        const q = (x: number): number => x ? p(x - 1) * 2 : 1;
        out += p(4) + " ";
    } finally {
        const s = (x: number): number => x ? t(x - 1) : 5;
        const t = (x: number): number => x ? s(x - 1) : 6;
        out += s(3) + " ";
    }
    for (const w of ["x", "y"]) {
        const g = (n: number): string => n ? h(n - 1) + w : "";
        const h = (n: number): string => n ? g(n - 1) + "-" : "";
        out += g(4) + " ";
    }
    return out;
}

let moduleTexts = "";
{
    const a = (x: number): number => x > 0 ? b(x - 1) : 10;
    const b = (x: number): number => x > 0 ? a(x - 1) : 20;
    moduleTexts += a(3) + "," + a(4) + " ";
}

const kept: (() => number)[] = [];
for (let i = 0; i < 3; i++) {
    const n = i * 10;
    function g(x: number): number { return x ? h(x - 1) + n : 0; }
    function h(x: number): number { return x ? g(x - 1) + 1 : i; }
    kept.push(() => g(2));
}

for (let i = 0; i < 2; i++) {
    const base = 3 + i;
    const m = (x: number): number => x ? n(x - 1) + base : 0;
    const n = (x: number): number => x ? m(x - 1) + 1 : base;
    moduleTexts += m(3) + "," + n(3) + " ";
}

// a function of a block hides a variable of its name around it, before it is declared as well (#2710)
const same = 5;

function hides(k: number) {
    const near = k;
    function a(x: number): number { return x ? same(x - 1) + 1 : 0; }
    function same(x: number): number { return x ? a(x - 1) + 1 : 7; }
    let out = "" + a(k);
    if (near) {
        out += "," + b(k);
        function b(x: number): number { return x ? near(x - 1) + 1 : 0; }
        function near(x: number): number { return x ? b(x - 1) * 2 : k; }
        out += "," + near(1);
    }
    return out + "," + near;
}

function main() {
    check("hides", hides(3) + "," + same, "10,9,0,3,5");

    check("in a function", inFunction(3), ",aba.bab odd 9 6 -x-x -y-y ");
    check("nothing taken", inFunction(0), "0 6 -x-x -y-y ");
    for (const f of kept) moduleTexts += f() + ",";
    check("in the module", moduleTexts, "20,10 10,5 13,6 1,11,21,");
    assert(failed == 0);
    print("done.");
}
