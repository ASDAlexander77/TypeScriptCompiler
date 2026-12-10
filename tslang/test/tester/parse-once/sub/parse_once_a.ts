// imports its sibling: named from this file's directory, not the main file's
import { plus } from "./parse_once_b";

export function twice(x: number): number {
    return plus(x, x);
}
