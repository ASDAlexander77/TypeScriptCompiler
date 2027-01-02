// a dictionary of any values, held as unknown or any, read as an object type or an interface (#3058)
interface Login { login: string }
interface Counts { n: number; s?: string }
interface Nested { owner: { login: string } }
class Named implements Login { login = "class"; }

const texts: Record<string, string> = { login: "ms" };
const u: unknown = texts;
console.log((u as { login: string }).login, (u as Login).login);
const numbers: Record<string, number> = { a: 1, n: 2.5 };
const n: unknown = numbers;
console.log((n as { a: number; n: number }).n + 1, (n as Counts).n, (n as Counts).s === undefined);
const lists: Record<string, string[]> = { tags: ["x", "y"] };
const l: any = lists;
const t: { tags: string[] } = l;
console.log(t.tags.join());
const mixed: Record<string, string | number> = { s: "x", n: 3 };
const m: unknown = mixed;
console.log((m as { s: string; n: number }).s, (m as { s: string; n: number }).n + 1);
const deep: Record<string, Record<string, string>> = { owner: { login: "in" } };
const d: unknown = deep;
console.log((d as { owner: { login: string } }).owner.login, (d as Nested).owner.login);
const optional = u as { login: string; note?: string };
console.log(optional.note ?? "no note");

const all: unknown[] = [new Named(), texts, { login: "object" }, { login: "any" } as Record<string, unknown>];
for (const one of all) console.log((one as Login).login);

function as<T>(value: unknown) {
  return value as T;
}
console.log(as<{ login: string }>(texts).login, as<Counts>(numbers).n);
console.log("done.");
