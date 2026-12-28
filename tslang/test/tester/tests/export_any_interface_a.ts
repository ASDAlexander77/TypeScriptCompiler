import { Named, nameOf } from './export_any_interface_generic';

class Item implements Named {
    constructor(public v: string) {}
    name(): string { return "A" + this.v; }
}

export function nameA(): string {
    const x: any = new Item("1");
    return "" + (<Named>x).name();
}

export function genericNameA(): string {
    const x: any = new Item("2");
    return nameOf<any>(x);
}

export function makeItemA(): any {
    return new Item("3");
}
