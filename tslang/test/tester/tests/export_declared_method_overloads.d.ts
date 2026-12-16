// What export_declared_method_overloads.ts exports, written by hand: its names are then the ones written here, without
// the module (#1577), and import_declared_method_overloads.ts declares them so
declare class Fmt {
    tag: string;
    constructor(tag: string);
    show(x: number, digits: number): string;
    show(x: string): string;
}
