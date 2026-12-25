// An error by design under -mm=own: @borrows crossed the module boundary on a function that returns an object
// (#2476), so the view may not be kept where it could outlive the text it reads.
import './export_own_markers'

function first(n: number): View {
    const text = "ab" + n;
    return viewOf(text);
}

function main() {
    print(first(1).length);
}
