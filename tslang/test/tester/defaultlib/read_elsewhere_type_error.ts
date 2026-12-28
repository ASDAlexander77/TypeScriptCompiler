import { make } from './read_elsewhere_type_error_made';

// A subclass of TypeError made in one module as an Error, held in an `any` in another, and read by the library's code
// alone: its own field is there too (#2640)
function main() {
    const a: any = make();
    const text = new URLSearchParams(a).toString();
    if (!text.includes("limit=10") || !text.includes("message=t")) {
        throw new TypeError("got " + text);
    }

    console.log("done.");
}
