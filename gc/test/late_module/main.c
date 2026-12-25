#include <windows.h>
#include <stdio.h>
#include "gc.h"
static int finalized = 0;
static void GC_CALLBACK fin(void *obj, void *cd) { (void)obj; (void)cd; finalized++; }
typedef void (*keep_fn)(int, void *); typedef void *(*get_fn)(int);
static void churn(void) { int i; for (i = 0; i < 200000; i++) { volatile char *p = (char *)GC_MALLOC(64 + (i & 255)); p[0] = 1; } GC_gcollect(); }
static void fill(keep_fn keep) { int i; for (i = 0; i < 4; i++) { int *o = (int *)GC_MALLOC(4096); o[0] = 1000 + i; o[1023] = 7; GC_REGISTER_FINALIZER(o, fin, 0, 0, 0); keep(i, o); } }
/* A collection between the loader's report that a module is unloaded and the moment its pages go: the roots that  */
/* collection finds must not be read once they are gone.  Registered after the collector's own notification, so it  */
/* runs after it.                                                                                                  */
static int collected_while_unloading = 0;
static VOID CALLBACK on_module(ULONG reason, const void *data, void *context) {
    (void)data; (void)context;
    if (reason == 2) { GC_gcollect(); collected_while_unloading++; }
}
static void watch_unloads(void) {
    typedef VOID (CALLBACK *notify_fn)(ULONG, const void *, void *);
    typedef LONG (NTAPI *register_fn)(ULONG, notify_fn, void *, void **);
    void *cookie = NULL;
    register_fn reg = (register_fn)(void *)GetProcAddress(GetModuleHandleA("ntdll.dll"), "LdrRegisterDllNotification");
    if (reg) reg(0, on_module, NULL, &cookie);
}
int main(void) {
    HMODULE h; keep_fn keep; get_fn get; int i, bad = 0; size_t n0, n1;
    GC_INIT();
    watch_unloads();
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
    if (finalized || bad) return 1;
    FreeLibrary(h);
    for (i = 0; i < 3; i++) churn();
    GC_invoke_finalizers();
    printf("unloaded again: finalized %d, collections while unloading %d\n", finalized, collected_while_unloading);
    return finalized == 4 ? 0 : 1;
}
