// Accepted under -mm=own since TSLANG 225 (USER RULING 11-27, TSLANG 219/221): the local takes a reference of its
// own where own cannot prove the borrow. It was refused because `local` borrows the global's value, but a call may store another value into
// the global - and destroy the one `local` reads - while `local` is still used.
let names: string[] = ["a", "b"];
function churn() {
    names = ["c"];
}
function main() {
    let local = names;
    churn();
    print(local.length);
}
