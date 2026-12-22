// A group that took no part in the match is undefined (#2125)
const m = "x".match(/(a)?x/)!;
console.log(m[1] === undefined, m.length, m[1] ?? "dflt", m[0], m[0].length);
const e = /(a)|(b)|()c/.exec("b")!;
console.log(e[1] === undefined, e[2], e[3] === undefined, e.length);
const empty = /()x/.exec("x")!;
console.log(empty[1] === "", empty[1] === undefined);
const [, first = "none", second = "none"] = "b".match(/(a)|(b)/)!;
console.log(first, second);
const named = "k=".match(/(?<key>\w+)=(?<value>\w+)?/)!;
console.log(named.groups!.key, named.groups!.value === undefined, named.groups!["value"] ?? "no value");
const key: string = named.groups!.key;
console.log(key.toUpperCase());
for (const one of "a1b".matchAll(/([a-z])(\d)?/g)) {
    console.log(one[1], one[2] ?? "-", one.index);
}
console.log("a1b2".match(/\d/g)!.join("+"), "a-b".match(/(\w)-(\w)/)!.slice(1).join());
console.log(`${m[1]}`, typeof m[1], m[1]?.length);
if (e[1]) console.log("a"); else if (e[2]) console.log("b", e[2].length);
const version = /^(\d+)\.(\d+)(?:-(\w+))?$/.exec("1.20");
if (version) {
    const [, major, minor, tag] = version;
    console.log(Number(major) + 1, parseInt(minor), tag);
}
console.log("2026-12".replace(/(\d+)-(\d+)/, (all, y, mo) => mo + "/" + y));
console.log("a,b".split(/(,)|(;)/).length);
console.log(m.map(x => x ?? "?").join("|"));
console.log(/(?<=(a)|(b))x/.exec("bx")![1] === undefined);
console.log("done.");
