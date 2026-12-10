import { Circle, area } from "./fd_shapes";

export function describe(r: number): string {
    const c = new Circle(r);
    return `area ${area(c)}`;
}
