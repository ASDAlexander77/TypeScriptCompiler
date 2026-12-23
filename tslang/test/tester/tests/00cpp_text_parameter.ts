// A method C++ calls through the vtable gets C's text, with no length in front of it: a `string` parameter is a copy of
// it (#2424). C++ is played here by a second class over the same object, which gives a pointer into a buffer.
@cpp
class Callback {
    @slot(0) message(severity: u8, text: string): s32;
}

@cpp
class Caller {
    @slot(0) message(severity: u8, text: Ref<char> | null): s32;
}

let last = "";

@cpp
class Log extends Callback {
    lines = 0;

    message(severity: u8, text: string): s32 {
        this.lines++;
        if (text == null) return -1;
        last = text;
        return text.length + severity;
    }
}

function main() {
    const log = new Log();
    const cpp = <Caller><Opaque>log;
    const buffer = charsOf("::hello");
    assert(cpp.message(1, Ref(buffer[2])) == 6, "the length of the text");
    buffer[2] = 'J';
    assert(last == "hello" && last + "!" == "hello!", "a copy, kept past the call");
    assert(cpp.message(2, Ref(buffer[4])) == 5 && last == "llo", "another text");
    assert(cpp.message(3, null) == -1, "null stays null");
    assert(log.message(0, "own") == 3 && last == "own", "called with a string of the program's");
    assert(log.lines == 4, "four calls");
    print("done.");
}

function charsOf(text: string): char[] {
    const chars: char[] = [];
    for (let i = 0; i < text.length; i++) chars.push(text[i]);
    chars.push(<char>0);
    return chars;
}
