// Each file a compile reads is parsed once (parse-once.cmake): the check for a shared library holding an
// import used to parse every module reached through imports, and the import parsed it again.
import { twice } from "./sub/parse_once_a";

function main() {
    print(`twice ${twice(21)}`);
}
