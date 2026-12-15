// #1518: an integer field of a literal a function returns is a `number` where the object goes to a function that expects
// one, so that function changes this object and not a copy - also where the returning function is declared before the
// taking one, or is an arrow
function declaredFirst() { return { n: 2, i: 5 }; }

const arrowFirst = () => ({ n: 2 });

const arrowBlock = () => { return { n: 2 }; };

const functionExpression = function () { return { n: 2 }; };

interface Named { n: number }

function change(m: { n: number }) { m.n = 7.5; }

function changeNamed(m: Named) { m.n = 7.5; }

function declaredLast() { return { n: 2 }; }

function namedOnly() { return { n: 2 }; }

const arrowLast = () => ({ n: 2 });

function main() {
    const a = declaredFirst();
    change(a);
    assert(a.n == 7.5 && a.i == 5, "declared before the function that takes it");

    const b = arrowFirst();
    change(b);
    assert(b.n == 7.5, "an arrow before it");

    const c = arrowBlock();
    change(c);
    assert(c.n == 7.5, "an arrow with a block");

    const d = functionExpression();
    change(d);
    assert(d.n == 7.5, "a function expression");

    const e = declaredLast();
    change(e);
    assert(e.n == 7.5, "declared after it");

    const f = arrowLast();
    change(f);
    assert(f.n == 7.5, "an arrow after it");

    const g = namedOnly();
    changeNamed(g);
    assert(g.n == 7.5, "an interface");

    const local = () => ({ n: 2 });
    const h = local();
    change(h);
    assert(h.n == 7.5, "a local arrow");

    print("done.");
}
