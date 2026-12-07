// the default export under another name: found by the `// @default` line of the module's declarations
import other, { used, usedCount, makeSquare, __dunder, usedNames } from "./reached_module";
import * as all from "./reached_module";

function main() {
    print("used " + used(1) + " count " + usedCount + " default " + other() + " ns " + all.viaNamespace());
    print("area " + makeSquare(3).area() + " dunder " + __dunder() + " names " + usedNames.length);
}
