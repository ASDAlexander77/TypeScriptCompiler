/// <reference path="reached_reference_helper.ts" />
// names `used` only; the file it references, generated as source with it, names `unused2` (jit-cache-reached.cmake)
import { used } from "./reached_module";

function main() {
    print("used " + used(1) + " helper " + helper());
}
