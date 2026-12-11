// `export let g = null` is an `any` to the importer too, as in the module (#1197)
export let g = null;
export function set() {
    g = 5;
}
