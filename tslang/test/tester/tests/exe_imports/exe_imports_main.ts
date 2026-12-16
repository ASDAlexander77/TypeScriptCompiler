// GitHub #1144 item 7c: `tslang --emit=exe exe_imports_main.ts` compiles the .ts modules it imports - directly
// and through another - and links them (USER RULING 2026-12-07). It failed to link: "undefined reference to
// 'twice'". exe-imports.cmake builds it.
import { quadruple, counted, started, table } from "./exe_imports_a";
import { twice } from "./exe_imports_b";

// #1543: this ran before the imported modules' top-level code, and read `started` 0 and `table` empty
const next = started + 1;
const filled = table.length;
let sum = 0;
for (let i = 0; i < table.length; i++) sum += table[i];

function main() {
    assert(twice(21) == 42, "a function of a module imported directly");
    assert(quadruple(3) == 12, "a function calling into a module it imports");
    assert(counted() == 7, "a class of a module imported through another");
    assert(started == 10, "an imported module's top-level code ran");
    assert(next == 11 && filled == 5, "an import's values are made before the program's top-level code reads them");
    assert(sum == 20, "...and its arrays filled");
    print("done.");
}
