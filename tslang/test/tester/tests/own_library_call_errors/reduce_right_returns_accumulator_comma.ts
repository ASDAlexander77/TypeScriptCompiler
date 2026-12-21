function main() {
    const xs = [1, 2, 3];
    const a = xs.reduceRight((acc: number[], x) => (acc.push(x), acc), []);
    print(a.length);
}
