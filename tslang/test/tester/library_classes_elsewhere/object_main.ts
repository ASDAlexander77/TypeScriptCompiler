import { make } from './object_import';
declare function readKey(e: Error, key: string): string;
class Coded extends TypeError {
    public code = 42;
}
print(readKey(new Coded("a"), "code"), readKey(make(), "limit"), readKey(new Error("e"), "code"));
