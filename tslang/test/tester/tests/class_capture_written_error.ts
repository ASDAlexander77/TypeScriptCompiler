// -mm=own: the instances of a class hold copies of the locals its members read, so one that is written is an error (#2364)
function shared() {
    let total: number = 0;
    class Acc {
        add(n: number) { total += n; }
    }

    new Acc().add(2);
    return total;
}

print(shared());
