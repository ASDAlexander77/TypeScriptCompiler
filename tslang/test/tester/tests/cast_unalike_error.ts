// Values held in ways that have nothing to do with one another are never one another: each call below is an error, at its
// place and naming the types. They compiled with a warning (20005) that named no place, or, where both are a pointer, with
// none, and a meaningless value was passed (#2437). cast-unalike.cmake looks for an error at every line marked `// error`.

@value
class Frame {
    constructor(public readonly id: string) {}
}

class Plain {
    constructor(public id: string) {}
}

interface Named {
    id: string;
}

enum Color {
    Red,
    Green,
}

type Rec = { id: string };
type Pair = [number, string];
type Fn = () => number;

function int_(x: int) {}
function num(x: number) {}
function big(x: bigint) {}
function color(x: Color) {}
function rec(x: Rec) {}
function pair(x: Pair) {}
function arr(x: number[]) {}
function plain(x: Plain) {}
function fn(x: Fn) {}

// (a function stops at its first error, so each is in one of its own)
function fromFrameInt(v: Frame) { int_(v); } // error
function fromFrameNum(v: Frame) { num(v); } // error
function fromFrameBig(v: Frame) { big(v); } // error
function fromFrameColor(v: Frame) { color(v); } // error
function fromFrameArr(v: Frame) { arr(v); } // error
function fromFrameFn(v: Frame) { fn(v); } // error

function fromPlainInt(v: Plain) { int_(v); } // error
function fromPlainColor(v: Plain) { color(v); } // error
function fromPlainArr(v: Plain) { arr(v); } // error
function fromPlainFn(v: Plain) { fn(v); } // error

function fromNamedNum(v: Named) { num(v); } // error
function fromNamedColor(v: Named) { color(v); } // error
function fromNamedArr(v: Named) { arr(v); } // error
function fromNamedFn(v: Named) { fn(v); } // error

function fromRecBig(v: Rec) { big(v); } // error
function fromRecColor(v: Rec) { color(v); } // error
function fromRecArr(v: Rec) { arr(v); } // error
function fromRecFn(v: Rec) { fn(v); } // error

function fromPairBig(v: Pair) { big(v); } // error
function fromPairColor(v: Pair) { color(v); } // error
function fromPairFn(v: Pair) { fn(v); } // error

function fromArrayBig(v: number[]) { big(v); } // error
function fromArrayColor(v: number[]) { color(v); } // error
function fromArrayRec(v: number[]) { rec(v); } // error
function fromArrayPlain(v: number[]) { plain(v); } // error
function fromArrayFn(v: number[]) { fn(v); } // error

function fromNumberRec(v: number) { rec(v); } // error
function fromNumberPair(v: number) { pair(v); } // error
function fromNumberArr(v: number) { arr(v); } // error
function fromNumberFn(v: number) { fn(v); } // error

function fromIntRec(v: int) { rec(v); } // error
function fromIntPair(v: int) { pair(v); } // error
function fromIntFn(v: int) { fn(v); } // error

function fromBooleanRec(v: boolean) { rec(v); } // error
function fromBooleanPair(v: boolean) { pair(v); } // error
function fromBooleanArr(v: boolean) { arr(v); } // error
function fromBooleanFn(v: boolean) { fn(v); } // error

function fromColorRec(v: Color) { rec(v); } // error
function fromColorPair(v: Color) { pair(v); } // error
function fromColorPlain(v: Color) { plain(v); } // error
function fromColorFn(v: Color) { fn(v); } // error

function fromStringRec(v: string) { rec(v); } // error
function fromStringPair(v: string) { pair(v); } // error
function fromStringFn(v: string) { fn(v); } // error

// written as a cast, too
function assertedNumber(v: Frame) { num(<number>v); } // error
function assertedClass(v: number[]) { plain(<Plain>v); } // error

function main() {
    print("done.");
}
