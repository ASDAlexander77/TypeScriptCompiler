// The same object literal given for an interface in a generic of a namespace and in the program: one table of the
// interface, not two of one name (#2913). Each line is a program compared with Node
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

interface O_1 { one?: boolean; two?: boolean; } namespace ns_1 { export function take_1(n: string, o?: O_1) { log(`${n};`); } export class Box_1<T = int> { n = ""; constructor(n: string) { this.n = n; } clear() { take_1(this.n, { one: true, two: true }); } } export function make_1<T = int>(n: string) { return new Box_1(n); } } function main1_1() { const b_1 = ns_1.make_1("a"); ns_1.take_1("b_1", { one: true, two: true }); b_1.clear(); } main1_1();
check("1", "b_1;a;");
interface O_2 { one?: boolean; two?: boolean; } namespace ns_2 { export function take_2(n: string, o?: O_2) { log(`${n};`); } export class Box_2<T = int> { n = ""; constructor(n: string) { this.n = n; } clear() { take_2(this.n, { one: true, two: true }); } } } function main1_2() { const b_2 = new ns_2.Box_2("a"); ns_2.take_2("b_2", { one: true, two: true }); b_2.clear(); } main1_2();
check("2", "b_2;a;");
interface O_3 { one?: boolean; two?: boolean; } namespace ns_3 { export function take_3(n: string, o?: O_3) { log(`${n};`); } export function g_3<T>(x: T) { take_3("g_3", { one: true, two: true }); return x; } } ns_3.take_3("b", { one: true, two: true }); log(`${ns_3.g_3(3)};`); ns_3.g_3("s");
check("3", "b;g_3;3;g_3;");
interface O_4 { f(): number; } namespace ns_4 { export function take_4(o: O_4) { log(`${o.f()};`); } export class Box_4<T = int> { clear() { take_4({ f() { return 1; } }); } } export function make_4<T = int>() { return new Box_4(); } } const b_4 = ns_4.make_4(); ns_4.take_4({ f() { return 1; } }); b_4.clear();
check("4", "1;1;");
interface O_5 { k: number; } namespace ns_5 { export function take_5(o: O_5) { log(`${o.k};`); } export namespace mm_5 { export class Box_5<T = int> { clear() { take_5({ k: 2 }); } } export function make_5<T = int>() { return new Box_5(); } } } const b_5 = ns_5.mm_5.make_5(); ns_5.take_5({ k: 1 }); b_5.clear();
check("5", "1;2;");

print("done.");
