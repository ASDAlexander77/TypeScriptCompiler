add_mlir_library(TypeScriptAsyncRuntime
  STATIC
  AsyncRuntime.cpp
  AsyncGCThreads.cpp
  ProcessHeap.cpp
  DynamicRuntime.cpp
  UncaughtException.cpp
  StdioDefinitions.cpp
  # print() in a library through the program's stdout (#1997)
  ProgramOutput.cpp
  # adapters of functions compared across libraries (#2723)
  FunctionAdapters.cpp
  # f16 conversions, which MSVC's runtime does not have (compiler-rt/README.md)
  HalfTruncSingle.c
  HalfTruncDouble.c
  HalfExtendSingle.c
  HalfExtendDouble.c
  # gpuLaunch (GPU prototype): loads the CUDA driver at run time, no toolkit needed
  GpuRuntime.c
  # npuMatMul: the NPU through Level Zero's graph extension
  NpuRuntime.c

  EXCLUDE_FROM_LIBMLIR

  # For gc.h only - AsyncGCThreads.cpp registers the pool's workers with the collector when the
  # program is a `gc` one. The collector itself is linked into the executable, not into here.
  LINK_LIBS PRIVATE
  BDWgc::gc
)
