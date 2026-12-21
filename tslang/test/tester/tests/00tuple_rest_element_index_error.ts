// An element of a tuple ending in a rest element is read at a known index only (#2018): one known at run time only is
// an error, not a wrong value
type Args = [name: string, ...nums: number[]];
function g(a: Args, i: number) { return a[i]; }
function main() { print(g(["x", 2], 1)); }
