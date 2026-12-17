// an object literal returned: the arrows in it take their results from the declared return type (#1681)
let c = 0;
let i = 0;
type Step = { next: () => { value: number | undefined, done: boolean } };
interface Maker { make: () => { value: number }; twice(): { value: number }; }
function steps(): Step { return { next: () => i < 2 ? { value: i++, done: false } : { value: undefined, done: true } }; }
function maker(): Maker { return { make: () => ({ value: c++ }), twice() { return { value: c * 2 }; } }; }
const arrow = (): { n: () => number } => ({ n: () => c++ });
function main() {
    const s = steps(); assert(s.next().value == 0 && s.next().value == 1 && s.next().done);
    const m = maker(); m.make(); assert(m.make().value == 1 && m.twice().value == 4 && arrow().n() == 2);
    print("done.");
}
main();
