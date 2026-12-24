import { makeTree, sumOf, Json, makeJson, countOf, Inner } from "./export_recursive_records"

console.log("sum: " + sumOf(makeTree()));
console.log("count: " + countOf(makeJson()));
const json: Json = [1, [2]];
console.log("made here: " + countOf(json));
console.log("in a namespace: " + Inner.isText(Inner.makeLeaf()));
console.log("done.");
