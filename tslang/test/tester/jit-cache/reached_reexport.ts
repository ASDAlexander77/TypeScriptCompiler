// re-exports what it does not name itself: every declaration of the module is kept (jit-cache-reached.cmake)
export { unused1 } from "./reached_module";
import { used } from "./reached_module";

function main() {
    print("used " + used(1));
}
