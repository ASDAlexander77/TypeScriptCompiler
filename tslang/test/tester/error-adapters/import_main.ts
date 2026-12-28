// Errors thrown in one module and read through any in another, both ways: each module names the library's adapters.
import { fail, describe, failCoded, CodedError } from './import_lib';

function main() {
    try {
        fail("luck");
    } catch (e: any) {
        console.log(e["name"], e["message"], "line" in e, Object.keys(e).length);
        for (const k in e) {
            console.log("  key", k);
        }

        console.log(e);
    }

    console.log(describe(() => { throw new TypeError("both modules have it"); }));
    console.log(describe(() => { throw new RangeError("the first has it"); }));
    console.log(describe(() => { fail("more luck"); }));
    console.log(describe(() => { failCoded(false); }));
    console.log(describe(() => { throw new CodedError("made here"); }));
    for (const asError of [false, true]) {
        try {
            failCoded(asError);
        } catch (e: any) {
            console.log(e["name"], e["message"], e["code"], "code" in e, Object.keys(e).join(), e instanceof CodedError);
        }
    }

    console.log(describe(() => { }));
    console.log("ALL DONE");
}
