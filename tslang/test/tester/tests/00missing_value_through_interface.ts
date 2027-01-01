// -mm=rc: a field of a @value type that may be missing, read through an interface, takes a reference as any other field's read
// does. It took none and gave one back: the object it holds was freed by the first read (#3025)
class Ball { constructor(public n: number) {} }
interface Thing { n: number; }
@value interface Hit { readonly thing: Thing; readonly dist: number; }
interface Holder { hit?: Hit; }
class Box { hit?: Hit; }
function main() {
    const box = new Box();
    const view: Holder = box;
    box.hit = { thing: new Ball(7), dist: 1 };
    let sum = 0;
    for (let i = 0; i < 1000; i++) { if (view.hit !== undefined) sum += view.hit.thing.n + view.hit.dist; const other = [new Ball(i), new Ball(i+1), new Ball(i+2)]; if (other[0].n < 0) sum++; }
    assert(sum == 8000 && box.hit!.thing.n == 7, "kept over reads");
    view.hit = undefined;
    assert(view.hit === undefined && box.hit === undefined, "missing");
    print("done.");
}
main();
