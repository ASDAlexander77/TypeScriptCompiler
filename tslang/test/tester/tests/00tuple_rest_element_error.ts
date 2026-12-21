// `...r` of a tuple ending in a rest element starts where that one does: from before it the elements and that array
// would have to be joined, which is not done (#2018). An error, not a wrong value
type Args = [name: string, ...nums: number[]];
function f(...a: Args) { const [...all] = a; return all.length; }
function main() { print(f("s", 1)); }
