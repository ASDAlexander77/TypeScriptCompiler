// String append builder under --di: the builder's hidden length and capacity are not debug locals - the only
// local named `s` is the string (the IR test fails on a second one).

function main() {
    let s = "ab";
    s += "c";
    s += "d";
    print(s);
}
