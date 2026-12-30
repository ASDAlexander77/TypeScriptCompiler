// A value read before a call that gives its place another one, and used after it (#2763: -mm=rc read freed memory)
let got = "";
function put(text: any) { got += `${text};`; }

class N { t: string; constructor(n: number) { this.t = "t" + n; } }
class O {
    n = new N(1); a = [new N(2), new N(3)]; tup: [string, N] = ["tu" + 1, new N(4)];
    ch() { this.n = new N(11); this.a = [new N(12), new N(13)]; this.tup = ["tu" + 11, new N(14)]; return 1; }
}

function chains() {
    const o = new O();
    put(o.a?.[o.ch()].t); put(o.a?.[0].t + o.ch()); put((o.n?.t ?? "q") + o.ch());
    put(`${o.a?.[1]?.t}${o.ch()}`); const fresh = new O(); const kept = (fresh.a ?? [])[fresh.ch()].t; put(kept);
}

function inTuple(o: O) { return o.tup[1].t + o.ch(); }
const file = new O();
function ofFile() { return file.tup[1].t + file.ch(); }

function cases(o: O) {
    switch (o.n.t) { case "x" + o.ch(): return "x"; case "t1": return "one"; }
    return "none";
}

function leaving() {
    const o = new O();
    for (let i = 0; i < 3; i++) {
        switch (o.n.t) { case "x" + o.ch(): continue; case "t1": put("one"); break; case "t11": put("eleven"); continue; }
        put("after");
    }
}

chains();
put(inTuple(new O())); put(ofFile());
const both = new O(); put(cases(both)); put(cases(both));
leaving();
assert(got == "t3;t121;t111;t131;t3;t41;t41;one;none;one;after;eleven;eleven;", got);
print("done.");
