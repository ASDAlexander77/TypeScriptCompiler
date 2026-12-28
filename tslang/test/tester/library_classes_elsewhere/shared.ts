// exports what names classes of the default library: its declarations use them, and declare none again (#2638)
export class Refused extends TypeError {
    public code = 5;
}
export function messageOf(e: Error): string {
    return e.message;
}
export function refuse(text: string): RangeError {
    return new RangeError(text);
}
export function sizeOf(m: Map<string, number>, at: Date): number {
    return at.getTime() == 0 ? m.size : -1;
}
