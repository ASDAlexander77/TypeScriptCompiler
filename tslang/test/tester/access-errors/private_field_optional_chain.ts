class T { private v = 1; }
function main() { const t: T | null = new T(); print(t?.v); }
