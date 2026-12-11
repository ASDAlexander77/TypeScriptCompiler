// An import cycle: --emit=exe compiles own_program_cycle_b by itself, which calls 'keepIt' here, so the
// program's exports stay open (refused); the JIT makes the cycle one module and sees the move instead.
import { useB } from "./own_program_cycle_b";
export class Tag { constructor(public name: string) {} }
export function keepIt(arr: Tag[], t: Tag) { arr.push(t); }
function main() { useB(); }
