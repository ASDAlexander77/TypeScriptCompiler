// @check-reads false
/// <reference path="./numbers.d.ts" />
// each file's reads are checked as the file says, or as --check-reads does where it says nothing
import { onAt, onGeneric, On, OnOf } from "./on";
import { offAt, offGeneric, Off, OffOf } from "./off";
import { plainAt, plainGeneric, Plain, PlainOf } from "./plain";

function popped(): Numbers {
    const a: number[] = [];
    for (let i = 1; i <= 3; i++) a.push(i);
    a.pop();
    return a;
}

function main() {
    const onOf = new OnOf<number>(-1);
    for (let i = 1; i <= 3; i++) onOf.add(i);
    onOf.drop();
    const offOf = new OffOf<number>(-1);
    for (let i = 1; i <= 3; i++) offOf.add(i);
    offOf.drop();
    const plainOf = new PlainOf<number>(-1);
    for (let i = 1; i <= 3; i++) plainOf.add(i);
    plainOf.drop();
    print("main", popped()[2] ?? -1);
    print("on", onAt(popped(), 2), onGeneric(popped(), 2, -1), new On(3).at(2), onOf.at(2));
    print("off", offAt(popped(), 2), offGeneric(popped(), 2, -1), new Off(3).at(2), offOf.at(2));
    print("plain", plainAt(popped(), 2), plainGeneric(popped(), 2, -1), new Plain(3).at(2), plainOf.at(2));
    print("done.");
}
