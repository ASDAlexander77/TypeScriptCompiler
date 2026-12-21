class P { constructor(public n: number) {} }
function main() {
    const a = new Array<{ n: number }>(2).fill({ n: 0 });
    print(a.length);
}
