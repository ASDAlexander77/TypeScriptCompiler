// The collector's mark helpers join a collection only when the last one found enough alive; a small heap is marked by
// the collecting thread alone (gc/patches, #2468). A heap that grows past that size, shrinks and grows again takes both
// ways in one program, and changes between them: what is kept must stay whole across each change, and what is
// dropped must not keep the heap large. The test also runs with the size set so that every collection has helpers,
// and so that none has (GC_MARK_HELP_MIN_KB).

class Item {
    constructor(public id: number, public twin: Item | null) {
    }
}

// short-lived objects: each is dropped a few allocations later
function churn(count: int): number {
    const ring: Item[] = [];
    for (let i = 0; i < 16; i++) {
        ring.push(new Item(0, null));
    }

    let sum: number = 0;
    for (let i = 0; i < count; i++) {
        const item = new Item(i, ring[(i + 1) & 15]);
        ring[i & 15] = item;
        sum += item.id;
    }

    return sum;
}

// some 10 MB that stays: pairs of objects that point at each other
function keep(count: int, first: number): Item[] {
    const kept: Item[] = [];
    for (let i = 0; i < count; i++) {
        const twin = new Item(first + i, null);
        const item = new Item(first + i, twin);
        twin.twin = item;
        kept.push(item);
    }

    return kept;
}

function whole(kept: Item[], first: number): boolean {
    for (let i = 0; i < kept.length; i++) {
        const item = kept[i];
        const twin = item.twin;
        if (item.id != first + i || twin == null || twin.id != first + i || twin.twin != item) {
            return false;
        }
    }

    return true;
}

function main() {
    let sum: number = 0;
    for (let round = 0; round < 3; round++) {
        // a small heap
        sum += churn(400000);

        // a large one
        let kept = keep(150000, round * 1000);
        sum += churn(400000);
        assert(whole(kept, round * 1000), "kept objects are whole while the heap is large");

        // half of it dropped, the other half kept through the collections of a small heap again
        kept.length = 20000;
        sum += churn(800000);
        assert(whole(kept, round * 1000), "kept objects are whole after the heap shrank");
        assert(kept.length == 20000, "kept length");
    }

    // 3 rounds of 0 + 1 + ... + 399999, twice, and of 0 + ... + 799999
    assert(sum == 3 * (79999800000 * 2 + 319999600000), "sum of the short-lived objects");
    print("done.");
}

main();
