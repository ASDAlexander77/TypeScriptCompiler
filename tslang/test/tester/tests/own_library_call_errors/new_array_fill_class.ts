class P { constructor(public n: number) {} }
function main() {
    const a = new Array(2).fill(new P(1));
    print(a.length);
}
