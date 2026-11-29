// TSLANG 229: callable interfaces naming each other, given closures that return themselves (not -mm=own: a closure
// holding itself is a second reference to it there). A function given to one was "invalid cast"; an untyped arrow
// takes its parameter and result types from the interface's call signature.

interface P { (x: number): Q }
interface Q { (s: string): P }

let trail = "";

function main() {
    const p: P = (x) => { trail += "p" + x; return (s: string) => { trail += "q" + s; return p; }; };
    p(1)("r")(2);
    assert(trail == "p1qrp2", "mutual callable interfaces, untyped arrow");

    trail = "";
    const p2: P = (x: number): Q => { trail += "x" + x; return (s: string): P => { trail += "y" + s; return p2; }; };
    p2(3)("t");
    assert(trail == "x3yt", "mutual callable interfaces, typed arrows");

    print("done.");
}
