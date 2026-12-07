// names neither Dog, Puppy, Horn nor Derived, nor Unused or Mute (jit-cache-reached.cmake)
import { Speaker, makeSpeaker, makeAny, makePuppyAny, makeHornAny, makeBase } from "./reached_classes";

function main() {
    const speaker: Speaker = makeAny();
    const said = speaker.speak();
    const puppy: Speaker = makePuppyAny();
    const horn: Speaker = makeHornAny();
    print("speak " + makeSpeaker().speak() + " any " + said + " base " + makeBase().name());
    print("puppy " + puppy.speak() + " horn " + horn.speak());
}
