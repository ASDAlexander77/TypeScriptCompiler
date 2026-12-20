/// <reference path="pg_box.ts" />
import { Shape } from "./pg_shapes";

export function sides() {
    const box = new Box<string>();
    box.set(0, "a");
    return new Shape().sides + box.items.length;
}
