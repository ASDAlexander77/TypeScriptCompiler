interface S { name: string, tag?: string }
interface Q { name: string, tag: string }
function f(s: S) {
    const y = s as Q;
    print(y.tag);
}
function main() {
    f({ name: "n" + 1, tag: "t" + 1 });
}
