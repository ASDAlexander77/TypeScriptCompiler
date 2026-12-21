function main() {
    const os = [{ n: 1 }, { n: 2 }];
    print(os.reduceRight((a, b) => ({ n: a.n + b.n })).n);
}
