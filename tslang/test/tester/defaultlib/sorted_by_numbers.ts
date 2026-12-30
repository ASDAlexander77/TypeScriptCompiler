// An array of integers sorted, searched and folded by functions of numbers, and given where a `number[]` is expected: the array
// itself (#2802), in every memory model
const xs = [3, 1, 2];
xs.sort((a: number, b: number) => a - b);
print(xs.join());

const by = (sign: number) => (a: number, b: number) => (a - b) * sign;
const ys = [2, 3, 1];
ys.sort(by(-1));
print(ys.join());
ys.sort(by(1)).push(7);
print(ys.join());

const lengths = ["ccc", "a", "bb"].map(s => s.length);
lengths.sort((a: number, b: number) => b - a);
print(lengths.join());

interface Held { k: number[] }
function pushTo(h: Held) { h.k.push(5); }
const held = { k: [3, 1, 2] };
pushTo(held);
print(held.k.join());

const rows = [[2, 1], [0, 5]];
rows.sort((p: number[], q: number[]) => p[0] - q[0]);
print(rows.map(r => r.join()).join("|"));

const all = [3, 1, 2];
all.forEach((v, i, whole: number[]) => { whole[i] = v * 2; });
print(all.join());

let first = 0;
let rest: number[] = [];
[first, ...rest] = [7, 8, 9].map(v => v);
print(first, rest.length, rest.join());

print("done.");
