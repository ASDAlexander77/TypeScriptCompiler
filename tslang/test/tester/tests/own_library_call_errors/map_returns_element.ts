// #2089: the callback gives back what the array owns: one error, at the program's call
function main() {
    const nested = [["a", "b"], ["c"]];
    const same = nested.map(x => x);
    print(same.length);
}
main();
