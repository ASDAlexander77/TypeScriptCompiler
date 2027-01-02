// functions looked up and compared in arrays and unions (#3081), and the other kinds with a null among them
const f = () => 1, g = () => 2;
const fs: (() => number)[] = [f, g];
console.log(fs.indexOf(g), fs.includes(f), fs.indexOf(() => 1));
const orNull: ((() => number) | null)[] = [null, g];
console.log(orNull.indexOf(g), orNull.indexOf(f), orNull.includes(null), orNull.includes(g));
type Value = number | (() => number);
function same(a: Value, b: Value) { return a === b; }
console.log(same(f, f), same(f, g), same(1, 1), same(1, f), same(f, 1));
function isF(h: (() => number) | null) { return h === f; }
console.log(isF(f), isF(g), isF(null));
const names: (string | null)[] = ["a", null, "b"];
console.log(names.includes("b"), names.includes("c"), names.includes(null), names.indexOf("b"));
const flags: (boolean | null)[] = [true, null];
console.log(flags.includes(false), flags.includes(true), flags.indexOf(null));
const sizes: (number | null)[] = [1.5, null];
console.log(sizes.includes(1.5), sizes.includes(2), sizes.indexOf(null));
console.log("done.");
