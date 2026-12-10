// A cold JIT cache run declares a module from the declarations of an import compiled earlier in the run
// (finished-decls.cmake): fd_user.ts, smaller than fd_shapes.ts, is compiled after it, and declares it from its .d.ts.
import { describe } from "./fd_user";

function main() {
    print(describe(3));
}
