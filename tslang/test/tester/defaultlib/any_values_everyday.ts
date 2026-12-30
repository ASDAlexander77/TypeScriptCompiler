// everyday values held as an `any`
// (each program as Node runs it: the .expected is its output)

function b_aob00() {
    let t: any = [{ n: 2 }, { n: 1 }]; console.log(t.sort((a, b) => a.n - b.n)[0].n);
}
b_aob00();

function b_aob01() {
    let t: any = [{ n: 2 }, { n: 1 }]; console.log(t.map(o => o.n).join());
}
b_aob01();

function b_aob02() {
    let t: any = [{ n: 2 }, { n: 1 }]; console.log(t.find(o => o.n === 1).n);
}
b_aob02();

function b_aob03() {
    let t: any = [{ n: 2 }, { n: 1 }]; console.log(t.filter(o => o.n > 1).length);
}
b_aob03();

function b_arr00() {
    let t: any = [3,1,2]; console.log(t.sort((a, b) => a - b).join());
}
b_arr00();

function b_arr01() {
    let t: any = [3,1,2]; console.log(t.toSorted((a, b) => b - a).join());
}
b_arr01();

function b_arr02() {
    let t: any = [3,1,2]; console.log(t.keys().next().value);
}
b_arr02();

function b_arr03() {
    let t: any = [3,1,2]; console.log([...t.entries()].length);
}
b_arr03();

function b_arr04() {
    let t: any = [3,1,2]; console.log(t.toString());
}
b_arr04();

function b_arr05() {
    let t: any = [3,1,2]; console.log(t.at(-1));
}
b_arr05();

function b_arr06() {
    let t: any = [3,1,2]; console.log(t.flat().length);
}
b_arr06();

function b_arr07() {
    let t: any = [3,1,2]; console.log(t.fill(0).join());
}
b_arr07();

function b_arr08() {
    let t: any = [3,1,2]; console.log(t.lastIndexOf(1));
}
b_arr08();

function b_arr09() {
    let t: any = [3,1,2]; console.log(t.findLast(x => x > 1));
}
b_arr09();

function b_arr10() {
    let t: any = [3,1,2]; console.log(t.flatMap(x => [x, x]).length);
}
b_arr10();

function b_arr11() {
    let t: any = [3,1,2]; console.log(t.reduceRight((a, b) => a + b));
}
b_arr11();

function b_arr12() {
    let t: any = [3,1,2]; console.log(t.toReversed().join());
}
b_arr12();

function b_arr13() {
    let t: any = [3,1,2]; console.log(t.with(0, 9).join());
}
b_arr13();

function b_arr14() {
    let t: any = [3,1,2]; console.log(t.values().next().value);
}
b_arr14();

function b_ast00() {
    let t: any = ["b","a"]; console.log(t.sort((a, b) => a < b ? -1 : 1).join());
}
b_ast00();

function b_ast01() {
    let t: any = ["b","a"]; console.log(t.sort((a, b) => a.localeCompare(b)).join());
}
b_ast01();

function b_ast02() {
    let t: any = ["b","a"]; console.log(t.map(x => x.toUpperCase()).join());
}
b_ast02();

function b_ast03() {
    let t: any = ["b","a"]; console.log(t.map((x, i) => x + i).join());
}
b_ast03();

function b_boo00() {
    let b: any = true; console.log(b.toString());
}
b_boo00();

function b_boo01() {
    let b: any = true; console.log(b + 1);
}
b_boo01();

function b_boo02() {
    let b: any = true; console.log(b === true);
}
b_boo02();

function b_boo03() {
    let b: any = true; console.log(`${b}`);
}
b_boo03();

function b_dat00() {
    let d: any = new Date(0); console.log(d.getTime());
}
b_dat00();

function b_dat01() {
    let d: any = new Date(0); console.log(d.toISOString());
}
b_dat01();

function b_dat02() {
    let d: any = new Date(0); console.log(d.getUTCFullYear());
}
b_dat02();

function b_dat03() {
    let d: any = new Date(0); console.log(d > new Date(-5));
}
b_dat03();

function b_dat04() {
    let d: any = new Date(0); console.log(d instanceof Date);
}
b_dat04();

function b_dat05() {
    let d: any = new Date(0); console.log(JSON.stringify(d));
}
b_dat05();

function b_jsn00() {
    let t: any = JSON.parse(`[{"n":2,"s":"b"},{"n":1,"s":"a"}]`); console.log(t.sort((a, b) => a.n - b.n)[0].n);
}
b_jsn00();

function b_jsn01() {
    let t: any = JSON.parse(`[{"n":2,"s":"b"},{"n":1,"s":"a"}]`); console.log(t.sort((a, b) => a.s < b.s ? -1 : 1)[0].s);
}
b_jsn01();

function b_jsn02() {
    let t: any = JSON.parse(`[{"n":2,"s":"b"},{"n":1,"s":"a"}]`); console.log(t.map(o => o.n).join());
}
b_jsn02();

function b_jsn03() {
    let t: any = JSON.parse(`[{"n":2,"s":"b"},{"n":1,"s":"a"}]`); console.log(t.reduce((a, o) => a + o.n, 0));
}
b_jsn03();

function b_jsn04() {
    let t: any = JSON.parse(`[{"n":2,"s":"b"},{"n":1,"s":"a"}]`); console.log(t[0].s > t[1].s);
}
b_jsn04();

function b_jsn05() {
    let t: any = JSON.parse(`[{"n":2,"s":"b"},{"n":1,"s":"a"}]`); console.log(t[0].n.toString());
}
b_jsn05();

function b_jsn06() {
    let t: any = JSON.parse(`[{"n":2,"s":"b"},{"n":1,"s":"a"}]`); console.log(t[0].n.toFixed(1));
}
b_jsn06();

function b_map00() {
    let m: any = new Map([["a", 1]]); console.log(m.set("b", 2).size);
}
b_map00();

function b_map01() {
    let m: any = new Map([["a", 1]]); console.log(m.delete("a"));
}
b_map01();

function b_map02() {
    let m: any = new Map([["a", 1]]); console.log(m.keys().next().value);
}
b_map02();

function b_map03() {
    let m: any = new Map([["a", 1]]); console.log(m.entries().next().value[0]);
}
b_map03();

function b_mfe00() {
    let m: any = new Map([["a", 1]]); let q = 0; console.log((m.forEach((v, k) => { q += v; }), q));
}
b_mfe00();

function b_mfe01() {
    let m: any = new Map([["a", 1]]); let q = 0; console.log((m.forEach(v => { q += v; }), q));
}
b_mfe01();

function b_num00() {
    let n: any = 3.5; console.log(n.toString());
}
b_num00();

function b_num01() {
    let n: any = 3.5; console.log(n.valueOf());
}
b_num01();

function b_num02() {
    let n: any = 3.5; console.log(n.toString(2));
}
b_num02();

function b_num03() {
    let n: any = 3.5; console.log(n.toExponential(1));
}
b_num03();

function b_num04() {
    let n: any = 3.5; console.log(n.toLocaleString());
}
b_num04();

function b_opt00() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o.no?.(1));
}
b_opt00();

function b_opt01() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o?.hi?.(1));
}
b_opt01();

function b_opt02() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o["hi"](5));
}
b_opt02();

function b_opt03() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o.toString());
}
b_opt03();

function b_opt04() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o.valueOf() === o);
}
b_opt04();

function b_opt05() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o.constructor === A);
}
b_opt05();

function b_set00() {
    let m: any = new Set([1, 2]); let q = 0; console.log((m.forEach(v => { q += v; }), q));
}
b_set00();

function b_set01() {
    let m: any = new Set([1, 2]); let q = 0; console.log(m.add(3).size);
}
b_set01();

function b_set02() {
    let m: any = new Set([1, 2]); let q = 0; console.log([...m].length);
}
b_set02();

function b_set03() {
    let m: any = new Set([1, 2]); let q = 0; console.log(m.has(2));
}
b_set03();

function b_str00() {
    let s: any = "Hello"; console.log(s.at(-1));
}
b_str00();

function b_str01() {
    let s: any = "Hello"; console.log(s.charAt(1));
}
b_str01();

function b_str02() {
    let s: any = "Hello"; console.log(s.substring(1,3));
}
b_str02();

function b_str03() {
    let s: any = "Hello"; console.log(s.toLowerCase());
}
b_str03();

function b_str04() {
    let s: any = "Hello"; console.log(s.toString());
}
b_str04();

function b_str05() {
    let s: any = "Hello"; console.log(s.valueOf());
}
b_str05();

function b_str06() {
    let s: any = "Hello"; console.log(s.normalize());
}
b_str06();

function b_str07() {
    let s: any = "Hello"; console.log(s.split("l").length);
}
b_str07();

function b_str08() {
    let s: any = "Hello"; console.log(s.trimEnd());
}
b_str08();

function b_str09() {
    let s: any = "Hello"; console.log(s.replaceAll("l","x"));
}
b_str09();

print("done.");
