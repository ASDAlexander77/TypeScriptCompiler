// A tuple is a value: given for a `T[]`, what is written to the array would be lost (#2975). For a `readonly T[]` it is given
// as an array of its elements (00tuples_as_readonly_arrays).
function add(l: number[]) {
    l.push(3);
    return l.length;
}

function main() {
    const t: [number, number] = [1, 2];
    print(add([...t]));
    print(add(t));
}
