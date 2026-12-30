// A module's `const` whose function is written with other parameter types than the constant's (#2743)
let got = "";
function put(text: string) { got += text + ";"; }

type A = (p: any) => void;
const arr: (p: any) => void = (p: number[]) => { put(`${p.length}`); };
const text: A = (p: string) => { put(`${p.length}`); };
const shape: A = (p: { n: string }) => { put(`${p.n}`); };
const fewer: (a: number, b: number) => void = (a: number) => { put(`${a}`); };
const same: (a: number) => number = (a: number) => a > 0 ? a + same(a - 1) : 0;
const untyped: A = p => { put(`${"any"}`); };

arr([1, 2]);
text("abc");
shape({ n: "s" });
fewer(1, 2);
put(`${same(3)}`);
untyped(1);
assert(got == "2;3;s;1;6;any;", got);
print("done.");
