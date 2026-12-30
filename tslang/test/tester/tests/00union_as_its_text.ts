// `v as string` of a union with null or a function (#2782): the string, or a TypeError
type F = (() => number) | string | null;
function lengthOf(v: F): number { try { return (v as string).length; } catch (e) { return -1; } }
assert(lengthOf("abc") == 3 && lengthOf(null) == -1 && lengthOf(() => 1) == -1);

type N = number | string | null;
function lengthOfN(v: N): number { try { return (v as string).length; } catch (e) { return -1; } }
assert(lengthOfN("ab") == 2 && lengthOfN(null) == -1);
function next(v: N): number { return (v as number) + 1; }
assert(next(4) == 5);

function told(v: F): string { return typeof v === "function" ? "f" + v() : `${v}`; }
assert(told("a") == "a" && told(() => 3) == "f3" && told(null) == "null");
print("done.");
