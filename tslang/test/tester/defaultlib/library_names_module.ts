export interface Worker { n: number }
export interface Headers { a: string }
export function mk(n: number): Worker { return { n }; }
