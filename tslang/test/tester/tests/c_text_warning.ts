// C's own text where the program says `string` (#2424): a callback C calls, and a variable C writes a pointer into
declare function each(callback: Opaque): void;
declare function first(text: string, end: Reference<string>): int;
declare function second(text: string, end: Ref<Ref<char>>): int;

function takesText(text: string): void { print(text); }
function takesPointer(text: Ref<char>): void { print(<string>text); }

function test() {
    each(<Opaque>takesText);
    each(<Opaque>takesPointer);

    let end = "";
    first("abc", Ref(end));

    let at: Ref<char> = Ref("abc"[0]);
    second("abc", Ref(at));
}

function main() { print("done."); }
