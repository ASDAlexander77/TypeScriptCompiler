// An imported module of a program keeps its exports open: --emit=exe of own_program_import_keeps_main.ts
// refuses 'keepIt' here (the program's module calls it, and is not told it keeps 't').
export class Tag { constructor(public name: string) {} }
export function keepIt(arr: Tag[], t: Tag) { arr.push(t); }
