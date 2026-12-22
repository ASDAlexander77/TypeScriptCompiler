// console.log as Node lays it out: classes, dates, regular expressions, typed arrays, bigints, string escapes,
// fields that may be missing, breaks at 80 characters and columns of over six items (#2137, #2139-#2147), compared
// with console_log_layout.expected
class Q {}
class R extends Q {}
type T = { v: number; l?: T };
interface LN { v: number; prev: LN | null }
type U = { a: number; b: U | null };

function main() {
    console.log(Q);
    console.log([Q], [R]);
    console.log(new Date(0), [new Date(0)]);
    console.log(/x/gi, [/a/]);
    const bytes = new Uint8Array([1, 2]);
    console.log(bytes, new Float64Array(2));
    console.log(15n, [1n], { a: 2n });
    console.log(["a\nb", "it's", "q\\", "tab\t"]);
    const t: T = { v: 1, l: { v: 2 } };
    console.log(t);
    const none: LN = { v: 3, prev: null };
    console.log(none);
    const u: U = { a: 1, b: null };
    console.log(u);
    const rows = [{ id: "1", name: "Smith, J", score: "10" }, { id: "2", name: "Lee", score: "20" }];
    console.log(rows);
    console.log([0, 1, 2, 3, 4, 5, 6]);
    const many: number[] = [];
    for (let i = 0; i < 120; i++) many.push(i * 7);
    console.log(many);
    const words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"];
    console.log(words);
    const some: { a?: number; b: number } = { a: 1, b: 2 };
    delete some.a;
    console.log(some, JSON.stringify(some), Object.keys(some));
    console.log([{}], {}, []);
    print("done.");
}
