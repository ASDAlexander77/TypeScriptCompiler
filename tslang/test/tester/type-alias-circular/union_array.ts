// A type alias that contains an array of itself: the array holds it by its name (#1616).
type Json = number | Json[];

function main() {
    const j: Json = 1;
    print("ok");
}
