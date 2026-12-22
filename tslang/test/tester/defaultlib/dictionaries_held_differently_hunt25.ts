// a Record given as one whose values are held differently (#2381, #2391): a new one, entry by entry
const texts: Record<string, string> = { a: "1", b: "2" };
const maybe: Record<string, string | undefined> = texts;
console.log(maybe.a, maybe["b"], maybe.c, Object.keys(maybe));

const numbers: { [k: string]: number | undefined } = { a: 1, b: 2.5 };
const sure = numbers as Record<string, number>;
console.log(sure.a + sure.b, Object.values(sure));

const mixed: Record<string, number | string> = sure;
console.log(mixed.a, mixed);

function count(r: Record<string, string | undefined>): number {
    return Object.keys(r).length;
}
console.log(count(texts));

// a match's groups as they are typed by everyone
const parts = "7-9".match(/(\d)-(\d)/)!;
const named: Record<string, string> = Object.fromEntries(["id", "pid"].map((k, i) => [k, parts[i + 1]]));
console.log(named.id, named.pid.length, named);
const groups: Record<string, string> = "a=1".match(/(?<k>\w)=(?<v>\w)/)!.groups!;
console.log(groups.k + groups.v);

// one that is missing reads as undefined
const left: Record<string, string> = Object.fromEntries(["x", "y"].map((k, i) => [k, /(a)|(b)/.exec("b")![i + 1]]));
console.log(left.x, left.y);
console.log("done.");
