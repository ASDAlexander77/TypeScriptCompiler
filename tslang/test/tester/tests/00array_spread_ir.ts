// `[...a]` of an array of numbers: the room for the elements made once, then a loop the optimizer copies several
// elements at a time by (#2479). Pushed one by one, each element looked whether the block has room for it.
export function copied(a: number[]): number[] { return [...a]; }
export function joined(a: number[], b: number[]): number[] { return [0, ...a, ...b]; }

const a = [1, 2, 3];
const b = copied(a);
b[0] = 9;
assert(a[0] == 1 && b.length == 3 && b[0] == 9 && b[2] == 3);
const j = joined(a, b);
assert(j.length == 7 && j[0] == 0 && j[3] == 3 && j[4] == 9 && j[6] == 3);
print("done.");
