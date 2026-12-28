import { messageOf, refuse, sizeOf, Refused } from './shared';
const sizes = new Map<string, number>();
sizes.set("a", 1);
print(messageOf(new Error("x")), messageOf(new Refused("y")), refuse("z").name, new Refused("w").code, sizeOf(sizes, new Date(0)));
