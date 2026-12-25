// An exported const of a literal (#2486): its value is known where it is read, in this module and in an importer.
export const N = 128;
export const HALF = 0.5;
export const ON = true;
export const NAME = "block";
export const BIG = 4294967296;
export const NEG = -3;
export let counter = 0;
export function bump(): void { counter++; }

// the bound of a loop: nothing is loaded in the loop, so it is vectorized
export function addHere(out: f32[], x: f32[]): void { for (let i = 0; i < N; i++) { out[i] += x[i]; } }
