// JSON.stringify of a dictionary whose values may be arrays (#2107)
function f(v: string[] | string | undefined) {
    return JSON.stringify(v!);
}

function main() {
    const r: Record<string, string | string[]> = { a: "x", b: ["y", "z"] };
    assert(JSON.stringify(r) == '{"a":"x","b":["y","z"]}', "a string or an array of them");
    const n: Record<string, number | number[]> = { a: 1, b: [2.5] };
    assert(JSON.stringify(n) == '{"a":1,"b":[2.5]}', "a number or an array of them");
    assert(f("q") == '"q"' && f(["z"]) == '["z"]', "an optional union");
    print("done.");
}

main();
