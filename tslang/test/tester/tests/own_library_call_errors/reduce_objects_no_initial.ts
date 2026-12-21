class V { constructor(public n: number) {} }
function main() {
    const vs = [new V(1), new V(3), new V(2)];
    const m = vs.reduce((a, b) => a);
    print(m.n);
}
