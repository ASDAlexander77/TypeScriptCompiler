import { Tag, keepIt } from "./own_program_import_keeps_lib";
function main() { const a: Tag[] = []; const t = new Tag("c"); keepIt(a, t); print(t.name, a.length); }
