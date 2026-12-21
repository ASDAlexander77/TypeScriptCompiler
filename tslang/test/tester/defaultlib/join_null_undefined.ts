// an array of null and undefined joined: its element type, null | undefined, made text was a null cast to a string,
// which strict null checks refuse (#2080); "" + it is "null" or "undefined"
function main() {
    assert([null, undefined].join("-") == "-", "null and undefined join as empty");
    assert([undefined, 1].join() == ",1", "undefined first");
    assert(["a", null].join() == "a,", "null last");
    const a: null | undefined = Math.random() > 2 ? null : undefined;
    assert("" + a == "undefined", "undefined text");
    const b: null | undefined = Math.random() < 2 ? null : undefined;
    assert(`${b}` == "null", "null text");
    print("ALL DONE");
}
