// names neither Dog nor Derived, nor Unused (jit-cache-reached.cmake)
import { Speaker, makeSpeaker, makeAny, makeBase } from "./reached_classes";

function main() {
    const speaker: Speaker = makeAny();
    const said = speaker.speak();
    print("speak " + makeSpeaker().speak() + " any " + said + " base " + makeBase().name());
}
