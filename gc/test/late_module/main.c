#include <windows.h>
#include <stdio.h>
#include "gc.h"
static int finalized = 0;
static void GC_CALLBACK fin(void *obj, void *cd) { (void)obj; (void)cd; finalized++; }
typedef void (*keep_fn)(int, void *); typedef void *(*get_fn)(int);
static void churn(void) { int i; for (i = 0; i < 200000; i++) { volatile char *p = (char *)GC_MALLOC(64 + (i & 255)); p[0] = 1; } GC_gcollect(); }
static void fill(keep_fn keep) { int i; for (i = 0; i < 4; i++) { int *o = (int *)GC_MALLOC(4096); o[0] = 1000 + i; o[1023] = 7; GC_REGISTER_FINALIZER(o, fin, 0, 0, 0); keep(i, o); } }
int main(void) {
    HMODULE h; keep_fn keep; get_fn get; int i, bad = 0; size_t n0, n1;
    GC_INIT();
    churn(); churn();                      /* collections before the module is there */
    n0 = GC_get_gc_no();
    h = LoadLibraryA("latedll.dll"); if (!h) { printf("no dll\n"); return 2; }
    keep = (keep_fn)GetProcAddress(h, "keep"); get = (get_fn)GetProcAddress(h, "get");
    fill(keep);
    { volatile char pad[4096]; for (i = 0; i < 4096; i++) pad[i] = 0; }   /* wipe stale stack copies */
    for (i = 0; i < 5; i++) churn();
    GC_invoke_finalizers();
    for (i = 0; i < 4; i++) { int *o = (int *)get(i); if (o[0] != 1000 + i || o[1023] != 7) bad++; }
    n1 = GC_get_gc_no();
    printf("collections %u, finalized %d, bad %d\n", (unsigned)(n1 - n0), finalized, bad);
    if (finalized || bad) return 1;
    FreeLibrary(h);
    for (i = 0; i < 3; i++) churn();
    GC_invoke_finalizers();
    printf("after unload: finalized %d\n", finalized);
    h = LoadLibraryA("latedll.dll"); keep = (keep_fn)GetProcAddress(h, "keep"); get = (get_fn)GetProcAddress(h, "get");
    finalized = 0; fill(keep);
    for (i = 0; i < 5; i++) churn();
    GC_invoke_finalizers();
    for (i = 0; i < 4; i++) { int *o = (int *)get(i); if (o[0] != 1000 + i) bad++; }
    printf("loaded again: finalized %d, bad %d\n", finalized, bad);
    return finalized || bad ? 1 : 0;
}
