// Boxes an error as an Error, and knows no other class (base_only_program.ts)
export function show(e: Error): string {
    const x: any = e;
    return new URLSearchParams(x).toString();
}
