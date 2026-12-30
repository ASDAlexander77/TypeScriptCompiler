// methods, comparisons and keys of what an `any` holds (#2794, #2796, #2798)
// (each program as Node runs it: the .expected is its output)

function a_arr00() {
    let t: any = [3, 1, 2]; t.push(0); console.log(t.length);
}
a_arr00();

function a_arr01() {
    let t: any = [3, 1, 2]; t.sort((a, b) => a - b); console.log(t.join());
}
a_arr01();

function a_arr02() {
    let t: any = [3, 1, 2]; console.log(t.map(x => x * 2).join());
}
a_arr02();

function a_arr03() {
    let t: any = [3, 1, 2]; console.log(t.filter(x => x > 1).length);
}
a_arr03();

function a_arr04() {
    let t: any = [3, 1, 2]; console.log(t.reduce((a, b) => a + b, 0));
}
a_arr04();

function a_arr05() {
    let t: any = [3, 1, 2]; console.log(t.indexOf(2));
}
a_arr05();

function a_arr06() {
    let t: any = [3, 1, 2]; console.log(t.includes(3));
}
a_arr06();

function a_arr07() {
    let t: any = [3, 1, 2]; console.log(t.slice(1, 3).length);
}
a_arr07();

function a_arr08() {
    let t: any = [3, 1, 2]; console.log(t.concat([9]).length);
}
a_arr08();

function a_arr09() {
    let t: any = [3, 1, 2]; console.log(t.reverse()[0]);
}
a_arr09();

function a_arr10() {
    let t: any = [3, 1, 2]; console.log(t.some(x => x > 2), t.every(x => x > 0));
}
a_arr10();

function a_arr11() {
    let t: any = [3, 1, 2]; console.log(t.find(x => x > 1), t.findIndex(x => x === 2));
}
a_arr11();

function a_arr12() {
    let t: any = [3, 1, 2]; t.forEach((x, i) => console.log(x, i));
}
a_arr12();

function a_arr13() {
    let t: any = [3, 1, 2]; console.log(t.pop(), t.shift(), t.length); t.unshift(7); console.log(t[0]);
}
a_arr13();

function a_arr14() {
    let t: any = [3, 1, 2]; console.log(t.splice(0, 1).length, t.length);
}
a_arr14();

function a_arr15() {
    let t: any = [3, 1, 2]; t.sort(); console.log(t.join("-"), t.at(-1), t.flat().length, String(t), t + "");
}
a_arr15();

function a_arr16() {
    let t: any = [3, 1, 2]; console.log([...t].length, Math.max(...t), t.keys().next().value);
}
a_arr16();

function a_des00() {
    let v: any = [1, 2, 3]; let a, b; [a, b] = v; console.log(a, b); [a, b] = [b, a]; console.log(a, b);
}
a_des00();

function a_des01() {
    let v: any = [1, 2, 3]; let a; [, a] = v; console.log(a); let r; [a, ...r] = v; console.log(a, r.length);
}
a_des01();

function a_des02() {
    let v: any = [1, 2, 3]; let k; ({ k } = { k: v[0] }); console.log(k); [v[0], v[1]] = [v[1], v[0]]; console.log(v.join());
}
a_des02();

function a_map00() {
    let m: any = new Map([["a", 1]]); console.log(m.get("a"), m.size, m.has("b")); m.set("b", 2); console.log(m.size); m.forEach((v, k) => console.log(k, v));
}
a_map00();

function a_map01() {
    let m: any = new Map([["a", 1]]); for (const [k, v] of m) console.log(k, v); console.log([...m.keys()].join(), [...m.entries()].length);
}
a_map01();

function a_map02() {
    let m: any = new Map([["a", 1]]); console.log(m instanceof Map, m instanceof Set);
}
a_map02();

function a_num00() {
    let n: any = 3.14159; console.log(n.toFixed(2));
}
a_num00();

function a_num01() {
    let n: any = 3.14159; console.log(n.toString());
}
a_num01();

function a_num02() {
    let n: any = 3.14159; console.log(Math.floor(n), Math.max(n, 5), Math.round(n));
}
a_num02();

function a_num03() {
    let n: any = 3.14159; console.log(n < 4, 4 > n, n >= 3.14159, n == 3.14159, n === 3.14159);
}
a_num03();

function a_num04() {
    let n: any = 3.14159; console.log(n + 1, n - 1, n * 2, n / 2, n % 2, n ** 2, -n, +n, n | 0, ~n);
}
a_num04();

function a_num05() {
    let n: any = 3.14159; n++; n += 2; console.log(n, `${n}`);
}
a_num05();

function a_num06() {
    let n: any = 3.14159; console.log(n.toPrecision(3), Number.isInteger(n), isNaN(n), parseInt(n));
}
a_num06();

function a_num07() {
    let n: any = 3.14159; console.log(n > 3 ? "y" : "n", !n, n && 1, n < "4", String(n), JSON.stringify(n));
}
a_num07();

function a_obj00() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o.constructor.name);
}
a_obj00();

function a_obj01() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o instanceof A, o instanceof Map, o instanceof Date);
}
a_obj01();

function a_obj02() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); const { x, z = 3 } = o; console.log(x, z);
}
a_obj02();

function a_obj03() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); const f = o.hi; console.log(typeof f);
}
a_obj03();

function a_obj04() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log(o.hi(2), o?.hi?.(1), o.no?.(1), o["hi"](5));
}
a_obj04();

function a_obj05() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); o.x++; o.x += 3; o["x"] *= 2; console.log(o.x, JSON.stringify(o));
}
a_obj05();

function a_obj06() {
    class A { x = 1; hi(n: number) { return this.x + n; } } let o: any = new A(); console.log({ ...o }.x, Object.assign({}, o).x, Object.keys(o).length, o.hasOwnProperty("x"), String(o));
}
a_obj06();

function a_str00() {
    let s: any = "Hello"; console.log(s < "World", s > "A", s <= "Hello", "A" < s);
}
a_str00();

function a_str01() {
    let s: any = "Hello"; console.log(s.indexOf("l"), s.includes("ell"), s.startsWith("H"), s.endsWith("o"));
}
a_str01();

function a_str02() {
    let s: any = "Hello"; console.log(s.trim(), s.padStart(7, "*"), s.repeat(2), s.concat("!"));
}
a_str02();

function a_str03() {
    let s: any = "Hello"; console.log(s.match(/l+/)[0], s.search(/l/), s.replace(/l/g, "L"));
}
a_str03();

function a_str04() {
    let s: any = "Hello"; console.log(s.at(-1), s.charAt(1), s.substring(1, 3), s.toLowerCase(), s.toString());
}
a_str04();

function a_str05() {
    let s: any = "Hello"; for (const c of s) console.log(c); console.log([...s].length, s[0]);
}
a_str05();

function a_str06() {
    let s: any = "Hello"; console.log(s + s, s == "Hello", s !== "x", s || "d", s && "e", !s);
}
a_str06();

function a_str07() {
    let s: any = "Hello"; console.log(s.localeCompare("Iello"), s.lastIndexOf("l"), s.split("l").length, s.codePointAt(0));
}
a_str07();

function k_p_u1() {
    let count; const text = "the cat the dog"; const freq = {} as { [w: string]: number }; for (const w of text.split(" ")) { count = freq[w]; freq[w] = count ? count + 1 : 1; } console.log(JSON.stringify(freq));
}
k_p_u1();

function k_p_u10() {
    const cfg: any = { a: { b: [10, 20] } }; const { a: { b: [x, y = 5, z = 7] } } = cfg; console.log(x, y, z); const { p = 3, ...rest } = { q: 1, r: 2 } as any; console.log(p, JSON.stringify(rest)); console.log({ ...cfg, c: 1 }.c, cfg?.a?.b?.[1], cfg.q?.r);
}
k_p_u10();

function k_p_u11() {
    const t: any = [3, 1, 2]; t.push(0); t.sort((a, b) => a - b); console.log(t.join(), t.map(x => x * 2).filter(x => x > 2).reduce((a, b) => a + b, 0), t.indexOf(2), t.includes(3), t.slice(1, 3).length, t.concat([9]).length, t.reverse()[0], t.some(x => x > 2), t.find(x => x > 1));
}
k_p_u11();

function k_p_u12() {
    const s: any = "Hello"; console.log(s.toUpperCase(), s.slice(1, 3), s.split("").reverse().join(""), s.replace("l", "L"), s.charCodeAt(0), s + 1, s.length * 2, s === "Hello", s < "World"); const n: any = 3.14159; console.log(n.toFixed(2), n * 2, n > 3, Math.floor(n), -n, n.toString(), `${n}`);
}
k_p_u12();

function k_p_u13() {
    class A { x = 1; hi(n: number) { return this.x + n; } } const o: any = new A(); console.log(o.hi(2), o.x, "x" in o, o instanceof A, o.constructor.name); o.x = 5; console.log(o.hi(0)); const f = o.hi; console.log(typeof f); const m: any = { go() { return this.k; }, k: 7 }; console.log(m.go()); m.k++; m["k"] += 2; console.log(m.go(), m.k--, m.k);
}
k_p_u13();

function k_p_u14() {
    const xs: unknown[] = [1, "a", null, undefined, { k: 1 }, [1], true, () => 1]; for (const x of xs) { if (typeof x === "number") console.log(x + 1); else if (typeof x === "string") console.log(x.length); else if (x === null) console.log("null"); else if (Array.isArray(x)) console.log("arr", x.length); else if (typeof x === "object") console.log("obj", Object.keys(x as object).join()); else console.log(typeof x); }
}
k_p_u14();

function k_p_u15() {
    function dbg(v: any): string { if (v === null) return "null"; if (Array.isArray(v)) return "[" + v.map(dbg).join(",") + "]"; if (v instanceof Date) return "D"; if (v instanceof Map) return "M" + v.size; if (typeof v === "object") return "{" + Object.keys(v).map(k => k + ":" + dbg(v[k])).join(",") + "}"; return String(v); } console.log(dbg({ a: [1, { b: null }], m: new Map([[1, 2]]), d: new Date(0), s: "x", u: undefined }));
}
k_p_u15();

function k_p_u17() {
    let result; try { result = JSON.parse("{bad"); } catch (e) { result = { error: e.name }; } console.log(result.error); let val; switch ("b" as string) { case "a": val = 1; break; case "b": val = "two"; break; } console.log(val);
}
k_p_u17();

function k_p_u18() {
    const reg = {} as Record<string, (...a: any[]) => any>; reg.add = (a, b) => a + b; reg.neg = a => -a; for (const k in reg) console.log(k, reg[k](1, 2)); const ops: any = { "+": (a, b) => a + b, "-": (a, b) => a - b }; console.log(ops["+"](1, 2), ops["-"](1, 2), Object.entries(ops).length);
}
k_p_u18();

function k_p_u2() {
    let prev; let runs = 0; for (const c of "aabbbc") { if (c !== prev) runs++; prev = c; } console.log(runs);
}
k_p_u2();

function k_p_u3() {
    let node; const q = [{ v: 1, kids: [{ v: 2, kids: [] as any[] }] }]; let s = 0; while ((node = q.shift())) { s += node.v; q.push(...node.kids); } console.log(s);
}
k_p_u3();

function k_p_u4() {
    let line; const ls = ["a", "b", ""]; let i = 0; while (line = ls[i++]) console.log(line); let idx; const h = "xaxax"; let from = 0; while ((idx = h.indexOf("a", from)) !== -1) { console.log(idx); from = idx + 1; }
}
k_p_u4();

function k_p_u5() {
    let parts; if ((parts = "a:b:c".split(":")).length > 2) console.log(parts[1], parts.length); let last; [, last] = parts; console.log(last);
}
k_p_u5();

function k_p_u7() {
    function sum(...xs) { let t = 0; for (const x of xs) t += x; return t; } console.log(sum(1, 2, 3), sum()); const add = (a, b) => a + b; console.log(add(1, 2), add("a", "b"));
}
k_p_u7();

function k_p_u8() {
    function group(xs, key) { const r = {} as any; for (const x of xs) { const k = key(x); if (!r[k]) r[k] = []; r[k].push(x); } return r; } const g = group([1, 2, 3, 4], x => x % 2 ? "odd" : "even"); console.log(JSON.stringify(g), g.odd.length, Object.keys(g).join());
}
k_p_u8();

function k_p_u9() {
    const data: any = JSON.parse('{"users":[{"id":1,"tags":["a","b"]},{"id":2,"tags":[]}],"n":null,"f":1.5}'); console.log(data.users.length, data.users[0].tags[1], data.users.map(u => u.id).join(), data.n, data.f + 1, data.zz); for (const u of data.users) for (const t of u.tags) console.log(u.id, t); data.users[1].id = 9; data.x = { y: 1 }; console.log(JSON.stringify(data));
}
k_p_u9();

print("done.");
