// An array's `length` written through a value of type any: from a number of any kind, a string, a boolean or null, each
// made a number as `<number>` makes it. (An object: any_array_length_objects.ts.)

function show(name: string, value: any) {
    const words: string[] = ["a", "b", "c"];
    const array: any = words;
    array.length = value;
    print(name, words.length, array.length);
}

function main() {
    const two = [1, 2];
    const anyTwo: any = two;
    show("array's length", two.length);
    show("string's length", "xy".length);
    show("any's length", anyTwo.length);

    const n: number = 2;
    show("number", n);
    show("literal", 1);
    const f32v: f32 = 2;
    show("f32", f32v);
    const f64v: f64 = 2;
    show("f64", f64v);
    const i8v: i8 = 2;
    show("i8", i8v);
    const s8v: s8 = 2;
    show("s8", s8v);
    const u8v: u8 = 2;
    show("u8", u8v);
    const i16v: i16 = 2;
    show("i16", i16v);
    const s16v: s16 = 2;
    show("s16", s16v);
    const u16v: u16 = 2;
    show("u16", u16v);
    const i32v: i32 = 2;
    show("i32", i32v);
    const s32v: s32 = 2;
    show("s32", s32v);
    const u32v: u32 = 2;
    show("u32", u32v);
    const i64v: i64 = 2;
    show("i64", i64v);
    const s64v: s64 = 2;
    show("s64", s64v);
    const u64v: u64 = 2;
    show("u64", u64v);
    show("bigint", 2n);

    show("string", "1");
    show("empty string", "");
    show("true", true);
    show("false", false);
    show("null", null);
    print("done.");
}
