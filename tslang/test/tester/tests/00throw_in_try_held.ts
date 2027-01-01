// ...those -mm=own refuses: a throw inside a try, and what the function holds there (#2979)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class C_sw3 { n: string; constructor(n: string) { this.n = n; } } let z_sw3 = 0; function f_sw3(i: number) { const c = new C_sw3("c" + i); const s = c.n + "!"; try { if (i % 2 == 0) throw c; } catch (e) { z_sw3++; if (i % 4 == 0) throw new C_sw3(s); } finally { z_sw3 += s.length; } return s; } for (let w_sw3 = 0; w_sw3 < 200; w_sw3++) { try { z_sw3 += f_sw3(w_sw3).length; } catch (e) { z_sw3 += 7; } } note(z_sw3);
check("sw3", "1290|");

class C_sw10 { n: string; constructor(n: string) { this.n = n; } } let z_sw10 = 0; function f_sw10(i: number) { const c = new C_sw10("c" + i); try { if (i % 2 == 0) throw c; } catch (e) { z_sw10++; if (i % 4 == 0) throw 5; } finally { z_sw10++; } return c.n.length; } for (let w_sw10 = 0; w_sw10 < 200; w_sw10++) { try { z_sw10 += f_sw10(w_sw10); } catch (e) { z_sw10 += 7; } } note(z_sw10);
check("sw10", "968|");

class C_sw11 { n: string; constructor(n: string) { this.n = n; } } let z_sw11 = 0; function f_sw11(i: number) { const c = new C_sw11("c" + i); try { if (i % 2 == 0) throw c; } catch (e) { z_sw11++; if (i % 4 == 0) throw c; } return c.n.length; } for (let w_sw11 = 0; w_sw11 < 200; w_sw11++) { try { z_sw11 += f_sw11(w_sw11); } catch (e) { z_sw11 += 7; } } note(z_sw11);
check("sw11", "918|");

print("done.");
