// a value whose [Symbol.iterator]() returns nothing gives no iterator (#1919)
const o = { [Symbol.iterator]() {} };
function* gen() { yield* o; }
function main() { for (const v of o) {} }
