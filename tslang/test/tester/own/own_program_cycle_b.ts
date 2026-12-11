import { Tag, keepIt } from "./own_program_cycle_a";
export function useB() { const a: Tag[] = []; const t = new Tag("c"); keepIt(a, t); print(t.name, a.length); }
