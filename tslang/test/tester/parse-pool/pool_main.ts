// The JIT cache's compiles share their parses (parse-pool.cmake): pool_c.ts is imported by both modules and each
// file is compiled on its own, yet each file is parsed once in the run.
import { left } from "./pool_a";
import { right } from "./pool_b";

function main() {
    print(`pool ${left(2) + right(3)}`);
}
