// An array literal of objects whose array field holds objects of integers in one and of numbers in another (#2054):
// `lines: [{ qty: 2 }]` and `lines: [] as { qty: number }[]` - each inner object made one of numbers. It was "invalid
// cast from {qty:s32}[] to {qty:number}[]".
function main() {
    const orders = [{ id: 1, lines: [{ qty: 2 }] }, { id: 2, lines: [] as { qty: number }[] }];
    assert(orders.length == 2 && orders[0].lines[0].qty == 2 && orders[1].lines.length == 0, "orders");
    orders[1].lines.push({ qty: 1.5 });
    orders[0].lines[0].qty += 0.25;
    assert(orders[0].lines[0].qty == 2.25 && orders[1].lines[0].qty == 1.5, "numbers");

    const groups = [{ l: [{ q: 2, name: "a" }] }, { l: [{ q: 2.5, name: "b" }] }];
    assert(groups[0].l[0].q + groups[1].l[0].q == 4.5 && groups[1].l[0].name == "b", "both literals");

    const nested = [{ rows: [{ cells: [1, 2] }] }, { rows: [{ cells: [0.5] }] }];
    assert(nested[0].rows[0].cells.join() == "1,2" && nested[1].rows[0].cells[0] == 0.5, "nested arrays");
    print("done.");
}
