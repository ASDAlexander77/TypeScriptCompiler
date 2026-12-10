/// <reference path="parse_once_shape.d.ts" />

export function plus(a: number, b: number): number {
    const s: ParseOnceShape = { v: a + b };
    return s.v;
}
