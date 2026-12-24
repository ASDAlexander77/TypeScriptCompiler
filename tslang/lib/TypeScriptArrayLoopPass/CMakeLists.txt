set(LLVM_LINK_COMPONENTS
  Analysis
  Core
  Support
  TransformUtils
  )

add_llvm_library(TypeScriptArrayLoopPass
  ArrayGrowVersioningPass.cpp
  ArrayLoopIntBoundPass.cpp
  ArrayNestAliasPass.cpp
  ArrayRangeCheckFormPass.cpp
  CharCodeAtPass.cpp
  FastReductionsPass.cpp
  IntegerSumPass.cpp
  LibraryMathPass.cpp

  ADDITIONAL_HEADER_DIRS

  DEPENDS
  intrinsics_gen
  )
