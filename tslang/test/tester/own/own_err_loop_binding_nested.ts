// -mm=own rejects, and --own-fallback=count too: a `for (let ...)` variable own leaves the loop's one (no copy for each
// iteration: the body assigns it, or it holds an object) passed on, by a closure made in the body, to a closure that
// leaves it - every such closure saw the loop's last value (it printed 6 6 6 and 3 3 3; rc 1 3 5 and 0 1 2), as a
// closure capturing it directly would, which was already refused
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
function churn() {
    const junk: S[] = [];
    for (let i = 0; i < 64; i++) junk.push(new S(999));
}
const hs: (() => number)[] = [];
function assigned() {
    for (let i = 0; i < 6; i++) {
        const mk = () => {
            hs.push(() => i);
        };
        mk();
        i++;
    }
}
function objects() {
    for (let p = new S(0); p.x < 3; p = new S(p.x + 1)) {
        const mk = () => {
            hs.push(() => p.x);
        };
        mk();
    }
}
function main() {
    assigned();
    objects();
    churn();
    let out = "";
    for (const h of hs) out = out + h() + " ";
    print(out);
}
