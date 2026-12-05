// -mm=own: a closure captured by another closure that escapes escapes with it - the inner one owns what it
// captures, and the frame may not use that after it (the outer closure is returned).
class Part {
    p: number[] = [];
    vert(x: number): void { this.p.push(x); }
}

function mk(seg: int): (t: number) => void {
    const part = new Part();
    const ring = (r: number): void => { for (let j = 0; j <= seg; j++) part.vert(r); };
    const cap = (t: number): void => { ring(t); };
    part.vert(0.0);
    return cap;
}

function main() {
    const f = mk(2);
    f(1.0);
}
