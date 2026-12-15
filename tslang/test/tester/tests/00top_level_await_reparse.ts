// A module's top-level `await` followed by an object literal, a parenthesized value or an array literal. The parser reads
// `await` as a name at first and parses such a statement again where it may be an await (reparseTopLevelAwait), but that
// never happened: no array of the tree had transform flags (aggregateChildrenFlags wrote them into a copy), the module was
// checked before it was marked as one, the syntax cursor was empty, and the statements around were not copied (addRange's
// result was dropped). `const foo = await { bar: 42 }` was "',' expected." (tsc's awaitObjectLiteral.ts)

export {};

let order = "";

const first = await { v: 1 };
order += "a";

const n = 10;
const pair = await [n, 2];
order += "b";

const tripled = await (n * 3);
order += "c";

await { ignored: true };
order += "d";

async function* gen() {
    yield 1;
    yield 2;
}

let sum = 0;
for await (const x of gen()) sum += x;

const last = await { done: true };

function main() {
    assert(first.v == 1, "await of an object literal");
    assert(pair[0] + pair[1] == 12, "await of an array literal");
    assert(tripled == 30, "await of a parenthesized value");
    assert(order == "abcd", "statements around the awaits kept, in order");
    assert(sum == 3, "for await at the top level");
    assert(last.done, "the last statement");
    print("done.");
}
