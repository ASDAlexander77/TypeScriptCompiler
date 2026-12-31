/** @jsx h */
/// <reference path="./numbers.d.ts" />
// a pragma beside it does not hide a file's reference
function h(tag: string, props: any, ...kids: any[]) { return tag; }
function main() {
    const n: Numbers = [1, 2];
    print(<a></a>, n[1]);
    print("done.");
}
