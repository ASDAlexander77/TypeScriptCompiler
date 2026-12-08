// GitHub #1144 item 7c: `tslang --emit=exe exe_imports_main.ts` compiles the .ts modules it imports - directly
// and through another - and links them (USER RULING 2026-12-07). It failed to link: "undefined reference to
// 'twice'". exe-imports.cmake builds it.
import { quadruple, counted, started } from "./exe_imports_a";
import { twice } from "./exe_imports_b";

function main() {
    assert(twice(21) == 42, "a function of a module imported directly");
    assert(quadruple(3) == 12, "a function calling into a module it imports");
    assert(counted() == 7, "a class of a module imported through another");
    assert(started == 10, "an imported module's top-level code ran");
    print("done.");
}
