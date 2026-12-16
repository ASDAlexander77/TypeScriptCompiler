// What decl_type.ts exports, written by hand: its names are then the ones written here, without the module (#1577), and
// emit_compiletime_func.ts declares them so
type Point = { x: number; y: number; };
declare function point(x: number, y: number): Point;
