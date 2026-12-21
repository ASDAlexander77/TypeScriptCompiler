// JSON.stringify of an object literal whose getter captures a local (#2029): under -mm=own the object borrows the
// captured variable, and a call whose callees overwrite fields of other types (the JsonValue it builds) cannot release
// what it borrows - it was "'o' borrows a value it does not own and cannot be stored"
function main() {
    let n = 0;
    const o = { get v() { return n; } };
    assert(JSON.stringify(o) == "{\"v\":0}", "a getter that captures");
    n = 5;
    assert(JSON.stringify(o) == "{\"v\":5}", "read again");
    const name = "ab";
    const p = { k: 1, get size() { return name.length; } };
    assert(JSON.stringify(p) == "{\"k\":1,\"size\":2}", "a getter beside a field");
    print("done.");
}
