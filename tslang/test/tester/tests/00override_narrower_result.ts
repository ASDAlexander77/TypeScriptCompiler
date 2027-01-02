// the override's result is converted where it is called through the base (#3090)
class A { m(): number | string { return 1; } s(): string | null { return null; } o(k: number, z?: string): number | undefined { return undefined; } }
class B extends A { m() { return "b"; } s() { return "s"; } o(k: number) { return k; } }
class C extends B { m() { return "c"; } }
function main() {
    const as: A[] = [new A(), new B(), new C()];
    const seen: string[] = [];
    for (const a of as) {
        const o = a.o(5, "q");
        seen.push(`${a.m()} ${a.s() ?? "null"} ${o === undefined ? "undefined" : o}`);
    }
    for (const line of seen) print(line);
    assert(seen[0] == "1 null undefined" && seen[1] == "b s 5" && seen[2] == "c s 5");
    print("done.");
}
main();
