// the text of a value that is one of two array types (#1676), and of missing elements (#1674)
function main() {
    const a = [[1], ["a"]];
    const b = [[1, null], [2]];
    const c = [[[1, null]], [[2]]];
    const d = [[1], [1.5]];
    const e = [[1, "x"], [2]];
    assert(`${a[0]}|${a[1]}|${b[0]}|${b[1]}` == "1|a|1,|2");
    assert(`${c[0]}|${c[1]}|${d[0]}|${d[1]}|${e[0]}|${e[1]}` == "1,|2|1|1.5|1,x|2");
    assert(`${a}|${b}|${d}` == "1,a|1,,2|1,1.5");

    const n: (number | undefined)[] = [1, undefined];
    const s: (string | null)[] = [null, "a", null];
    const x: any[] = [1, null, "b", undefined];
    assert(`${n}|${s}|${x}|${[true, false]}` == "1,|,a,|1,,b,|true,false");
    print("done.");
}

main();
