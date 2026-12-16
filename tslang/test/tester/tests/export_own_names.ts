// the names import_own_names.ts declares for itself are exported, or private, here (#1542)
import { deepUsed } from './export_own_names_deep'

export const x: number[] = [1, 2];
export const used = 5;
export function name(): string { return "lib"; }
export class Kind { v = 1; }
export interface Shape { q: number }
export type Text = number;
export enum Colour { Red = 7 }
const priv = 11;
function hidden() { return "hidden"; }
export function callHidden() { return `${hidden()}${priv}${deepUsed}${x.length}${name()}${new Kind().v}`; }
