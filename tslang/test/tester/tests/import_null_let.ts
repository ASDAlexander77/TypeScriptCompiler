import { g, set } from "./export_null_let";

function main() {
    assert(g === null, "starts as null");
    set();
    assert(g == 5, "then the number the module set");
    print("done.");
}
