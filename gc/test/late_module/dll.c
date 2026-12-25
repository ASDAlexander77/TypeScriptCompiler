__declspec(dllexport) void *kept[4];
__declspec(dllexport) void keep(int i, void *p) { kept[i] = p; }
__declspec(dllexport) void *get(int i) { return kept[i]; }
