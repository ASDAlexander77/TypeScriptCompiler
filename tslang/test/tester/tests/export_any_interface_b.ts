import { Named, nameOf } from './export_any_interface_generic';

class Item implements Named {
    constructor(public v: string) {}
    name(): string { return "B" + this.v; }
}

export function nameB(): string {
    const x: any = new Item("1");
    return "" + (<Named>x).name();
}

export function genericNameB(): string {
    const x: any = new Item("2");
    return nameOf<any>(x);
}

export function makeItemB(): any {
    return new Item("3");
}
