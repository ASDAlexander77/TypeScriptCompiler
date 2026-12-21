function main() {
    const a = [1, [2, [3]]];
    print(JSON.stringify(a.flat(Infinity)));
}
