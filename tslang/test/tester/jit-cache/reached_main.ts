import defaultFn, { used, usedCount, makeSquare } from "./reached_module";
import * as all from "./reached_module";

function main() {
    print("used " + used(1) + " count " + usedCount + " default " + defaultFn() + " ns " + all.viaNamespace());
    print("area " + makeSquare(3).area());
}
