set(LLVM_LINK_COMPONENTS
  Analysis
  Core
  ScalarOpts
  Support
  TransformUtils
  )

add_llvm_library(TypeScriptArrayLoopPass
  ArrayGrowVersioningPass.cpp
  ArrayLoopEntryPass.cpp
  ArrayLoopIntBoundPass.cpp
  ArrayNestAliasPass.cpp
  ArrayRangeCheckFormPass.cpp
  CarriedBoxPass.cpp
  CarriedFieldPass.cpp
  CarriedTextPass.cpp
  CharCodeAtPass.cpp
  CountedStepNoWrapPass.cpp
  WholeAddendPass.cpp
  CarriedSelectPass.cpp
  CountersMeetPass.cpp
  CounterStepRoomPass.cpp
  CharacterTextPass.cpp
  FastReductionsPass.cpp
  InstanceOfPass.cpp
  IntegerRemainderPass.cpp
  IntegerSumPass.cpp
  LibraryMathPass.cpp
  LoopObjectPass.cpp
  NarrowStoredValuePass.cpp
  NumberToIntPass.cpp

  ADDITIONAL_HEADER_DIRS

  DEPENDS
  intrinsics_gen
  )
