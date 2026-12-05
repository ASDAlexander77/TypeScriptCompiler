// -mm=own: a closure captured by another closure that is stored in a field escapes - what it captured is the
// closure's, and the frame may not use it after.
class Part {
    p: number[] = [];
    vert(x: number): void { this.p.push(x); }
}

class Holder {
    run: ((t: number) => void) | null = null;
}

function main() {
    const h = new Holder();
    const part = new Part();
    const ring = (r: number): void => { part.vert(r); };
    h.run = (t: number): void => { ring(t); };
    part.vert(0.0);
}
