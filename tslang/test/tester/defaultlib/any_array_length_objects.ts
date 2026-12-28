// An array's `length` written through a value of type any from an object: the number its valueOf gives, as JavaScript
// asks it - a Date's, a class's, an object literal's. What gives no number is a TypeError, the array left as it was.

class Two {
    valueOf() { return 2; }
}

function show(name: string, value: any) {
    const words: string[] = ["a", "b", "c"];
    const array: any = words;
    try {
        array.length = value;
        print(name, "written", words.length);
    } catch (e) {
        print(name, e instanceof TypeError ? "TypeError" : "another error", words.length);
    }
}

function main() {
    show("Date", new Date(2));
    show("class", new Two());
    show("literal", { valueOf() { return 2; } });
    show("not a number", "zz");
    print("done.");
}
