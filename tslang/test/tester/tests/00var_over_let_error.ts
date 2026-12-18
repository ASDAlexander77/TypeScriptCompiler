// a var of a name the block declares by let: an error, as in JavaScript and tsc (#1904)
function main() {
    {
        let f = 1;
        var f = 2;
        print(f);
    }
}
