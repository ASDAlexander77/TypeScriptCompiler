// pool_c.ts's default export under another name: a parse taken from the pool brings what reading the file recorded
// (which function is the default) to this compile too
import times10 from "./pool_c";

export function right(x: number): number {
    return times10(x) + 2;
}
