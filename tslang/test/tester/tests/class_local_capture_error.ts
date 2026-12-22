// A static member of a class declared in a function reads one of its locals: only an instance holds them
// (docs/classes-as-values-design.md section 3), so it is an error naming the variable.
function counter(start: number) {
    class Counter {
        n = 0;

        static first() {
            return start;
        }
    }

    return Counter.first();
}

function main() {
    print(counter(2));
}
