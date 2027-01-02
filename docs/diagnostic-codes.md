# tslang diagnostic codes

Every error and warning tslang itself reports ends with its number, `[tslang(N)]`, and the VS Code
extension shows it as `tslang(N)`, so tslang's messages are told apart from those of VS Code's own
TypeScript checker (`ts(N)`). tslang's own numbers start at 20001. The parser's messages keep tsc's
number (`tslang(1005)` is tsc's TS1005), because the parser is tsc's.

The numbers are written in the sources (`<< TSLANG_CODE(N)` after `emitError`/`emitWarning`).
`python scripts/diagnostic_codes.py` numbers new sites (same text, same number) and rewrites this file;
`--check` lists the sites that have no number yet.

In the text, `…` stands for the parts of the message made at compile time (names, types).

| Code | Kind | Message | Where |
|---:|---|---|---|
| 20001 | warning | losing this reference | CastLogicHelper.h |
| 20002 | error | cast from … to … is not supported | CastLogicHelper.h |
| 20003 | warning | using casting to undefined value | CastLogicHelper.h |
| 20004 | warning | types have different sizes:  … size of #…,  … size of # | CastLogicHelper.h |
| 20005 | warning | invalid cast from … to  | CastLogicHelper.h |
| 20006 | error | source array and destination array have different types, src: … dst:  | CastLogicHelper.h |
| 20007 | error | cast from …array type …type … to array type … is not supported | CastLogicHelper.h |
| 20008 | error | '++'/'--' on a get/set accessor property is not supported | CodeLogicHelper.h |
| 20009 | error | array literal is not supported for this element type | LLVMCodeHelper.h |
| 20010 | error | unsupported comparison operator for optional type | OptionalLogicHelper.h |
| 20011 | error | Not implemented operator for type 1: '…' | UnaryBinLogicalOrHelper.h |
| 20012 | error | Binary operation is not supported for type:  | UnaryBinLogicalOrHelper.h |
| 20013 | error | Not applicable logical operator for type: '…' | UnaryBinLogicalOrHelper.h |
| 20014 | warning | Not applicable logical operator for type: '…' | UnaryBinLogicalOrHelper.h |
| 20015 | error | unsupported comparison operator for undefined type | UndefLogicHelper.h |
| 20016 | error | Must be constant integer(…) | MLIRCodeLogic.h |
| 20017 | error | Must be constant string | MLIRCodeLogic.h |
| 20018 | error | Tuple member '…' can't be found | MLIRCodeLogic.h |
| 20019 | error | no defined function found for '…' | MLIRCodeLogic.h |
| 20020 | error | Can't get reference of the array, ensure const array is not used | MLIRCodeLogic.h, MLIRGenAccessCall.cpp, MLIRGenImpl.h |
| 20021 | error | splice needs the index to start at | MLIRCodeLogic.h |
| 20022 | error | Are you trying to get reference of constant object or variable? | MLIRCodeLogic.h |
| 20023 | error |  takes (array, index, value)… takes (array, index) | MLIRCodeLogic.h |
| 20024 | error | : the first argument is not an array but '…' | MLIRCodeLogic.h |
| 20025 | error | : the element type '…' owns memory; use an element assignment | MLIRCodeLogic.h |
| 20026 | error | expected …, but got … argument……s | MLIRCodeLogic.h |
| 20027 | error | : the … must be a constant integer | MLIRCodeLogic.h |
| 20028 | error | : the … flag must be a constant boolean | MLIRCodeLogic.h |
| 20029 | error | : the …  | MLIRCodeLogic.h |
| 20030 | error | : the syncscope must be a constant string | MLIRCodeLogic.h |
| 20031 | error | : the alignment … is not a power of two (0 is the natural one) | MLIRCodeLogic.h |
| 20032 | error | : expected a reference (ReferenceOf(x)), but got  | MLIRCodeLogic.h |
| 20033 | error | : the reference points at …, expected  | MLIRCodeLogic.h |
| 20034 | error | : the op code … is not one of 0 (xchg), 1 (add), 2 (sub), 3 (and), 4 (nand), 5 (or), 6 (xor), 7 (max), 8 (min), 9 (umax), 10 (umin), 11 (fadd), 12 (fsub), 13 (fmax), 14 (fmin), 15 (uinc_wrap), 16 (udec_wrap), 17 (usub_cond), 18 (usub_sat), 19 (fmaximum) or 20 (fminimum) | MLIRCodeLogic.h |
| 20035 | error | (text made at run time) | MLIRCodeLogic.h |
| 20036 | error | Enum member '…' can't be found | MLIRCodeLogic.h |
| 20037 | error | unsupported enum member value type | MLIRCodeLogic.h |
| 20038 | error | can't resolve type of property | MLIRCodeLogic.h, MLIRGenAccessCall.cpp |
| 20039 | error | property access on reference to type '…' is not supported | MLIRCodeLogic.h |
| 20040 | error | property access on object storage type '…' is not supported | MLIRCodeLogic.h |
| 20041 | error | unsupported class storage type:  | MLIRCodeLogic.h |
| 20042 | error | expression has no result | MLIRDefines.h |
| 20043 | error | function type result is not valid | MLIRDefines.h |
| 20044 | error | field '…' must be declared '…?: …' to implement the optional @… member '…' of '…' | MLIRTypeHelper.h |
| 20045 | error | field … not matching type: … and … in interface '…' for object '…' | MLIRTypeHelper.h |
| 20046 | error |  field can't be found for interface '…' in object '…' | MLIRTypeHelper.h |
| 20047 | error | method … not matching type: … and … in interface '…' for object '…' | MLIRTypeHelper.h |
| 20048 | error | async target width: unexpected aligned_alloc declaration …, expected an external (i64, i64) -> ptr | AsyncTargetWidthPass.cpp |
| 20049 | error | async target width: unexpected aligned_alloc call, expected two i64 arguments | AsyncTargetWidthPass.cpp |
| 20050 | error | A 'break' statement can only be used within an enclosing iteration or switch statement | LowerToAffineLoops.cpp, MLIRGenStatements.cpp |
| 20051 | error | A 'continue' statement can only be used within an enclosing iteration statement | LowerToAffineLoops.cpp, MLIRGenStatements.cpp |
| 20052 | error | property does not have set accessor | LowerToAffineLoops.cpp |
| 20053 | error | property does not have get accessor | LowerToAffineLoops.cpp |
| 20054 | error | property does not have an index set accessor | LowerToAffineLoops.cpp |
| 20055 | error | property does not have an index get accessor | LowerToAffineLoops.cpp |
| 20056 | error | a generator's resume point (…) is in code copied for more than one path; it can't be resumed | LowerToAffineLoops.cpp |
| 20057 | error | !! DEBUG TEST: reference to block defined in another region | LowerToAffineLoops.cpp |
| 20058 | error | 'main' takes argv as Ref<string> (C's char **), not string[]; read an argument with Deref(argv[i]) | LowerToAffineLoops.cpp |
| 20059 | error | expected 'main' to be 'main(argc?: i32 \| number, argv?: Ref<string>): void \| i32 \| number' | LowerToAffineLoops.cpp |
| 20060 | error | no 'typeof' name for type:  | LowerToLLVM.cpp |
| 20061 | error | ownership inference left a retain behind | LowerToLLVM.cpp |
| 20062 | error | -mm=own cannot count a value of type … yet (--own-fallback=count): its payload is reached through a type descriptor | LowerToLLVM.cpp |
| 20063 | error | ts.ReleaseContents of a type with no storage:  | LowerToLLVM.cpp |
| 20064 | error | -mm=own cannot make a value of this type immortal | LowerToLLVM.cpp |
| 20065 | error | length of a value of type … is not supported | LowerToLLVM.cpp |
| 20066 | error | unsupported string comparison operator | LowerToLLVM.cpp |
| 20067 | error | unsupported 'any' comparison operator | LowerToLLVM.cpp |
| 20068 | error | a C function taking or returning a record by value can only be called, not used as a value: '…' | LowerToLLVM.cpp |
| 20069 | error | a record passed by value to or returned from a C function can hold integers, pointers, floats and doubles only:  | LowerToLLVM.cpp |
| 20070 | error | a record passed by value to or returned from a C function isn't supported on this target yet | LowerToLLVM.cpp |
| 20071 | error | a C function with variable arguments can't take or return a record by value | LowerToLLVM.cpp |
| 20072 | error | parameter … of type … has no machine type | LowerToLLVM.cpp |
| 20073 | error | a record with floating-point fields passed by value to a C++ method isn't supported on this target yet | LowerToLLVM.cpp |
| 20074 | error | a record passed by value to a C++ method needs the MSVC ABI on x86-64, or the Itanium ABI on x86-64 or AArch64 | LowerToLLVM.cpp |
| 20075 | error | a C++ method returning a record with floating-point fields in registers isn't supported on this target yet | LowerToLLVM.cpp |
| 20076 | error | a C++ method returns a record of more than 16 bytes through a pointer on this target: mark it @ | LowerToLLVM.cpp |
| 20077 | error | unary '-'/'+' is not supported for this operand type | LowerToLLVM.cpp |
| 20078 | error | unary '!'/'~' is not supported for this operand type | LowerToLLVM.cpp |
| 20079 | error | unsupported unary operator | LowerToLLVM.cpp |
| 20080 | error | unsupported arithmetic operator | LowerToLLVM.cpp |
| 20081 | error | '\|\|' and '&&' of a logical op take two booleans | LowerToLLVM.cpp |
| 20082 | error | unsupported relational operator | LowerToLLVM.cpp |
| 20083 | error | unsupported reference type in load | LowerToLLVM.cpp |
| 20084 | warning | casting from optional (undefined) value | LowerToLLVM.cpp |
| 20085 | error | unsupported virtual symbol reference type | LowerToLLVM.cpp |
| 20086 | error | unsupported this-virtual symbol reference type | LowerToLLVM.cpp |
| 20087 | error | unsupported this symbol reference type | LowerToLLVM.cpp |
| 20088 | error | unsupported bound-function type in GetMethod | LowerToLLVM.cpp |
| 20089 | error | DEBUG TEST: reference to block defined in another region | LowerToLLVM.cpp |
| 20090 | error | DEBUG TEST: operator change stack without restoring it | LowerToLLVM.cpp |
| 20091 | error | module has no '…' attribute; MLIRGenModule sets it from the target triple's TargetMachine, and lowering will not guess a layout | LowerToLLVM.cpp |
| 20092 | error | invalid data layout '…':  | LowerToLLVM.cpp |
| 20093 | error | '…' binds symbol '…', which another declaration has with another type or value | LowerToLLVM.cpp |
| 20094 | error | can't rename global to @dllname '…' | LowerToLLVM.cpp |
| 20095 | error | '…' binds symbol '…', which @dllname/@linkname renames to '…' | LowerToLLVM.cpp |
| 20096 | error | '…' binds symbol '…', which is not a function | LowerToLLVM.cpp |
| 20097 | error | '…' binds symbol '…' with type …, but '…' declares it with type  | LowerToLLVM.cpp |
| 20098 | error | '…' and '…' both define symbol '…' | LowerToLLVM.cpp |
| 20099 | error | can't rename function to @dllname '…' | LowerToLLVM.cpp |
| 20100 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20101 | error | Can't resolve property '…' of type  | MLIRGenAccessCall.cpp |
| 20102 | error | '…' through a value of '…': only a static member can be reached through a class value | MLIRGenAccessCall.cpp |
| 20103 | error | Class can't be found  | MLIRGenAccessCall.cpp |
| 20104 | error | Class member '…' can't be found | MLIRGenAccessCall.cpp |
| 20105 | error | …class '…' missing 'virtual table' | MLIRGenAccessCall.cpp, MLIRGenImpl.h |
| 20106 | error | Class member '…' can't be resolved (dynamic import) | MLIRGenAccessCall.cpp, MLIRGenImpl.h |
| 20107 | error | indexer is not declared | MLIRGenAccessCall.cpp, MLIRGenImpl.h |
| 20108 | error | can't resolve type of indexer | MLIRGenAccessCall.cpp, MLIRGenImpl.h |
| 20109 | error | Can't resolve field/property/base '…' of class '…'  | MLIRGenAccessCall.cpp |
| 20110 | error | can't resolve property/field/base '…' of class '…'  | MLIRGenAccessCall.cpp |
| 20111 | error | Interface can't be found  | MLIRGenAccessCall.cpp |
| 20112 | error | Interface member … can't be found in interface '…' | MLIRGenAccessCall.cpp |
| 20113 | error | Element access with a non-constant index is not supported on this type; only array types and constant string keys (obj["literal"]) can be indexed | MLIRGenAccessCall.cpp, MLIRGenImpl.h |
| 20114 | error | reading a class by a string key gives any, which -mm=own does not allow: use a keyof key | MLIRGenAccessCall.cpp |
| 20115 | error | Enum reverse lookup by index is not supported | MLIRGenAccessCall.cpp |
| 20116 | error | access expression is not applicable to  | MLIRGenAccessCall.cpp |
| 20117 | error |  is npuLaunch's own | MLIRGenAccessCall.cpp |
| 20118 | error |  is npuRun's own | MLIRGenAccessCall.cpp |
| 20119 | error | .npuMatMulCall(c, a, b, m, n, k, form) is npuMatMul's own | MLIRGenAccessCall.cpp |
| 20120 | error | 's kernel is not a generator | MLIRGenAccessCall.cpp |
| 20121 | error | (kernel, n, ...args) needs a kernel and a count | MLIRGenAccessCall.cpp |
| 20122 | error | 's kernel uses 'this', which the GPU does not have: give the kernel what it needs of the object | MLIRGenAccessCall.cpp |
| 20123 | error | 's kernel writes '…', a variable of the function it is written in, which the GPU does not share: return it (gpuReduce), or write it to an array | MLIRGenAccessCall.cpp |
| 20124 | error | 's kernel takes '…' with no type: write it (a: number[]) | MLIRGenAccessCall.cpp |
| 20125 | error | 's kernel calls '…', a function of the function it is written in: make it a function of the program's (the GPU runs those) | MLIRGenAccessCall.cpp |
| 20126 | error | gpu snippet: a hole the call does not have | MLIRGenAccessCall.cpp |
| 20127 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20128 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20129 | error | inline_asm's flags are volatile, intel and alignStack, not '…' | MLIRGenAccessCall.cpp |
| 20130 | error | inline_asm takes one flags object, its last argument | MLIRGenAccessCall.cpp |
| 20131 | error | inline_asm's flags: no asm made by the call | MLIRGenAccessCall.cpp |
| 20132 | error | gpuMatMul(c, a, b, m, n, k, options?) takes 6 or 7 arguments: c = a·b of m x k and k x n | MLIRGenAccessCall.cpp |
| 20133 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20134 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20135 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20136 | error | gpuMatMul's options are transposeA, transposeB and accumulate, not '…' | MLIRGenAccessCall.cpp |
| 20137 | error | gpuMatMul takes transposeA or transposeB, not both | MLIRGenAccessCall.cpp |
| 20138 | error | gpuMatMul's c must not be a or b: it is written while they are read | MLIRGenAccessCall.cpp |
| 20139 | error | gpuMatMul's arrays are all float or all number:  | MLIRGenAccessCall.cpp |
| 20140 | error | npuMatMul(c, a, b, m, n, k, options?) takes 6 or 7 arguments: c = a·b of m x k and k x n | MLIRGenAccessCall.cpp |
| 20141 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20142 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20143 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20144 | error | npuMatMul's options are transposeA and transposeB, not '…' | MLIRGenAccessCall.cpp |
| 20145 | error | npuMatMul takes transposeA or transposeB, not both | MLIRGenAccessCall.cpp |
| 20146 | error | npuMatMul's arrays are f16[], Float16Array or NpuArray (the NPU computes in f16):  | MLIRGenAccessCall.cpp |
| 20147 | error | npuRun's arrow computes on the NPU: its parameters, numbers, + - * / **, comparisons, && \|\| ! and ? :, Math's abs, sqrt, exp, log, tanh, floor, ceil, max, min and pow, npuMatMul, npuConv2d, npuDepthwiseConv2d, npuConv1d, npuConv3d, npuMaxPool3d, npuAvgPool3d, npuMaxPool1d, npuAvgPool1d, npuGlobalMaxPool, npuGlobalAvgPool, npuMaxPool, npuAvgPool, npuBatchNorm, npuReshape, npuTranspose, npuConcat, npuSlice, npuGather, npuPad, npuResize, npuScatter, npuTopK, npuTopKIndices, npuLayerNorm, npuAttention, npuGroupNorm, npuGelu, npuSigmoid, npuRelu, npuSoftmax, npuSum, npuMean, npuReduceMax and npuReduceMin; not  | MLIRGenAccessCall.cpp |
| 20148 | error | npuRun's arrow: … takes … argument… arguments | MLIRGenAccessCall.cpp |
| 20149 | error | npuRun's arrow: … takes 2 arguments or more | MLIRGenAccessCall.cpp |
| 20150 | error | npuRun's arrow: …  | MLIRGenAccessCall.cpp |
| 20151 | error | npuRun's arrow: …(x) takes the input [N, C, ...] | MLIRGenAccessCall.cpp |
| 20152 | error | npuRun's arrow: npuGelu(x, { approximate? }?) takes approximate "none" (exact, by default) or "tanh", written in the call | MLIRGenAccessCall.cpp |
| 20153 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20154 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20155 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20156 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20157 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20158 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20159 | error | npuAttention's options are causal (true or false) and scale (a number more than 0), written in the call; not '…' as given | MLIRGenAccessCall.cpp |
| 20160 | error | npuRun's arrow: npuScatter(x, indices, updates, axis?) takes the array, the indices (whole numbers, 0 or more), the updates, and the axis written in the call (an integer, 0 by default) | MLIRGenAccessCall.cpp |
| 20161 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20162 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20163 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20164 | error | 's options are axis (an integer) and largest (true or false), written in the call, not '…' | MLIRGenAccessCall.cpp |
| 20165 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20166 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20167 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20168 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20169 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20170 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20171 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20172 | error | npuResize's mode is "nearest", "linear" or "cubic", not "…" | MLIRGenAccessCall.cpp |
| 20173 | error | npuResize's options are mode and alignCorners, written in the call, not '…' | MLIRGenAccessCall.cpp |
| 20174 | error | npuRun's arrow: npuGather(x, indices, axis?) takes the array, the indices (whole numbers, negative from the end), and the axis written in the call (an integer, 0 by default) | MLIRGenAccessCall.cpp |
| 20175 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20176 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20177 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20178 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20179 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20180 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20181 | error | npuPad's mode is "constant", "edge", "reflect" or "symmetric", not "…" | MLIRGenAccessCall.cpp |
| 20182 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20183 | error | npuPad's options are mode and value, not '…' | MLIRGenAccessCall.cpp |
| 20184 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20185 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20186 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20187 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20188 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20189 | error | npuRun's arrow:  | MLIRGenAccessCall.cpp |
| 20190 | error | npuRun's arrow: npuBatchNorm(x, gamma, beta, mean, variance, epsilon?) takes the input [N, C, ...] and four [C] | MLIRGenAccessCall.cpp |
| 20191 | error | npuRun's arrow: npuBatchNorm's epsilon is a number written in the call | MLIRGenAccessCall.cpp |
| 20192 | error | npuRun's arrow: …(x, { kernel, strides?, pads? }) takes the …input …[N, C, D, H, W]…[N, C, L]…[N, C, H, W]… and the window:  | MLIRGenAccessCall.cpp |
| 20193 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20194 | error | 's options are kernel, strides and pads, not '…' | MLIRGenAccessCall.cpp |
| 20195 | error | : kernel and strides at least 1, pads at least 0 | MLIRGenAccessCall.cpp |
| 20196 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20197 | error | npuRun's arrow: …(x, w, options?) takes the input …[N, C, D, H, W]…[N, C, L]…[N, C, H, W]… and the filters …[C x m, 1, kh, kw]…[O, C, kd, kh, kw]…[O, C, k]…[O, C, kh, kw] | MLIRGenAccessCall.cpp |
| 20198 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20199 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20200 | error | : groups at least 1 | MLIRGenAccessCall.cpp |
| 20201 | error | 's options are strides, pads, dilations…… and groups…, not '…' | MLIRGenAccessCall.cpp |
| 20202 | error | : strides and dilations at least 1, pads at least 0 | MLIRGenAccessCall.cpp |
| 20203 | error | npuRun's arrow: npuMatMul(x, y, options?) takes the two matrices | MLIRGenAccessCall.cpp |
| 20204 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20205 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20206 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20207 | error | npuRun's arrow takes … parameter… parameters…, and is given … input… inputs | MLIRGenAccessCall.cpp |
| 20208 | error | npuRun takes 8 inputs at most | MLIRGenAccessCall.cpp |
| 20209 | error | npuRun's arrow is one expression: `(x, ...) => expression` or `{ return expression; }` | MLIRGenAccessCall.cpp |
| 20210 | error | npuRun's results: a list of 1 to 8 arrays, [r0, r1, ...], and the arrow a list of as many expressions, (x, ...) => [e0, e1, ...] | MLIRGenAccessCall.cpp |
| 20211 | error | npuRun's input … is written in the call as [array, its sizes (1 to 5)] | MLIRGenAccessCall.cpp |
| 20212 | error | npuRun's arrays are f16[], Float16Array or NpuArray (the NPU computes in f16):  | MLIRGenAccessCall.cpp |
| 20213 | error | npuLaunch(kernel, n, ...arguments) takes a @kernel function, the number of elements, and the kernel's arguments after its index | MLIRGenAccessCall.cpp |
| 20214 | error | npuLaunch: '…' is not a @kernel function | MLIRGenAccessCall.cpp |
| 20215 | error | npuLaunch: '…' takes its index and … arguments; the call gives  | MLIRGenAccessCall.cpp |
| 20216 | error | npuLaunch: '…' runs on the NPU element-wise, so an index is …made of int and number parameters: '…' rounds it on the …CPU, declare it number | MLIRGenAccessCall.cpp |
| 20217 | error | npuLaunch: '…' runs on the NPU element-wise,  | MLIRGenAccessCall.cpp |
| 20218 | error | npuLaunch: '…' of '…' is an f16[], Float16Array or NpuArray (the NPU computes in f16), a number, or an int[] or number[] an index array, not '…?…' | MLIRGenAccessCall.cpp |
| 20219 | error | npuLaunch: '…' of '…' is an f16[], Float16Array or NpuArray (the NPU computes in f16) or a number, not '…': an int[] or number[] is read only, as …[…] or at an index made of … and numbers (a value, or an index: y[…[…]]) | MLIRGenAccessCall.cpp |
| 20220 | error | npuLaunch: '…' writes none of its arrays | MLIRGenAccessCall.cpp |
| 20221 | error | npuLaunch: '…' runs on the NPU element-wise, so it reads …another element than … only of an array it does not …write: '…' is written | MLIRGenAccessCall.cpp |
| 20222 | error | npuLaunch: '…' writes … arrays; a graph gives 8 results at most | MLIRGenAccessCall.cpp |
| 20223 | error | npuLaunch: '…' makes a graph of … constants and operations; the NPU's takes 490 at most (an unrolled loop grows with each pass) | MLIRGenAccessCall.cpp |
| 20224 | error | npuLaunch: '…' reads … arrays, numbers, shifted arrays and index comparisons; a graph takes 32 inputs at most | MLIRGenAccessCall.cpp |
| 20225 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20226 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20227 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20228 | error | gpuMap's function returns a number, an integer, a float or a boolean under -mm=own, not '…' | MLIRGenAccessCall.cpp |
| 20229 | error | gpuFilter's function says which elements to keep: it returns a boolean, not '…' | MLIRGenAccessCall.cpp |
| 20230 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20231 | error | gpuFold's arrow kernel takes no arguments: it uses the variables it needs | MLIRGenAccessCall.cpp |
| 20232 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20233 | error | gpuFold's kernel returns a number, an integer, a float, a boolean, or a tuple or object type of those, not '…' | MLIRGenAccessCall.cpp |
| 20234 | error | gpuFold's value is a number, an integer, a float, a boolean, an object type of those or a class under -mm=own, not '…' | MLIRGenAccessCall.cpp |
| 20235 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20236 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20237 | error | gpuSort(keys, values) sorts keys of numbers, floats or integers by their order, not '…': give it compare(x, y) too | MLIRGenAccessCall.cpp |
| 20238 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20239 | error | (kernel, n, ...args) needs a kernel and …a count…a thread count | MLIRGenAccessCall.cpp |
| 20240 | error |  takes a count, not a grid: …(kernel, n, ...args) | MLIRGenAccessCall.cpp |
| 20241 | error | 's first argument must name a @kernel function | MLIRGenAccessCall.cpp |
| 20242 | error | '…' is not a @kernel function | MLIRGenAccessCall.cpp |
| 20243 | error | '…' has a block that is not one: @kernel({ block: n }), { block: [x, y] } or { block: [x, y, z] }, constants, 1024 threads at most (z 64 at most) | MLIRGenAccessCall.cpp |
| 20244 | error |  runs '…' in blocks of its own: give it no { block } (gpuLaunch takes one) | MLIRGenAccessCall.cpp |
| 20245 | error | '…' has a block of … dimensions ([…]), which tiles a grid of …: gpuLaunch(…, [w, h], ...)…, [w, h, d], ...) | MLIRGenAccessCall.cpp |
| 20246 | error | a @kernel function takes the thread's index (int) first | MLIRGenAccessCall.cpp |
| 20247 | error | a @kernel launched on a grid of … takes its …x and y…x, y and z… (ints) first | MLIRGenAccessCall.cpp |
| 20248 | error |  … what its kernel returns: '…' has to return a number (number, float or an integer) | MLIRGenAccessCall.cpp |
| 20249 | error |  adds up… takes… 32- and 64-bit numbers: '…' returns an integer of … bits (return an int) | MLIRGenAccessCall.cpp |
| 20250 | error |  passes … arguments to '…', which takes  | MLIRGenAccessCall.cpp |
| 20251 | error | '…' takes '…' where a '…' is given | MLIRGenAccessCall.cpp |
| 20252 | error | a class object given to a @kernel has fields of numbers, booleans, tuples and object types of them, arrays of those, or other such objects (or arrays of them): … has another | MLIRGenAccessCall.cpp |
| 20253 | error | a @kernel takes an object type as an array's elements ('…[]', each object's fields copied in and back), not one object; give a named tuple, '…', whose fields the kernel is given by value | MLIRGenAccessCall.cpp |
| 20254 | error | a @kernel parameter is a number, or an array of numbers or of tuples and object types of numbers:  | MLIRGenAccessCall.cpp |
| 20255 | error | (a) takes an array of numbers, floats or 32-bit integers | MLIRGenAccessCall.cpp |
| 20256 | error | gpuSeed(s) takes the seed, a number: gpuSeed(42) | MLIRGenAccessCall.cpp |
| 20257 | error | .gpuMatMulCall(c, a, b, m, n, k, form, accumulate) is gpuMatMul's own | MLIRGenAccessCall.cpp |
| 20258 | error | .gpuPermute(a, order) takes an array and an int[] of its order | MLIRGenAccessCall.cpp |
| 20259 | error | .gpuBlank(a) takes an array of class objects, not …nothing | MLIRGenAccessCall.cpp |
| 20260 | error | .gpuCopyFields(to, from) takes two objects of a class | MLIRGenAccessCall.cpp |
| 20261 | error |  takes an object of a class | MLIRGenAccessCall.cpp |
| 20262 | error | .gpuBack(a) takes an array | MLIRGenAccessCall.cpp |
| 20263 | error | gpuSync() takes no arguments | MLIRGenAccessCall.cpp |
| 20264 | error | gpuTime(fn) takes the function to time: gpuTime(() => gpuLaunch(k, n, a)) | MLIRGenAccessCall.cpp |
| 20265 | error | gpuBatch(fn) takes the function to run | MLIRGenAccessCall.cpp |
| 20266 | error |  is for the CPU's code: a kernel is given the GpuArray as an array | MLIRGenAccessCall.cpp |
| 20267 | error | a GpuArray's elements are numbers (number, float, int, ...) or tuples and object types of those, not '…' | MLIRGenAccessCall.cpp |
| 20268 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20269 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20270 | error | (gpuArray) takes the GpuArray to free…gpuRead…(gpuArray[, array]) takes a GpuArray, and the array of its elements to read into…(gpuArray, array[, at[, from[, count]]]) takes a GpuArray and an array of its elements, and where to write in the first, from where in the second and how many | MLIRGenAccessCall.cpp |
| 20271 | error |  takes a GpuArray (made by gpuArray) first, not '…' | MLIRGenAccessCall.cpp |
| 20272 | error |  copies between a '…' and a '…', not a '…' | MLIRGenAccessCall.cpp |
| 20273 | error | (d, array, at, from, count): '…at…from…count…' is a number, not a '…' | MLIRGenAccessCall.cpp |
| 20274 | error |  is for the CPU's code: a kernel is given the NpuArray as an array | MLIRGenAccessCall.cpp |
| 20275 | error | npuArray(array) copies an f16[] or Float16Array to the NPU (it computes in f16), npuArray(n) makes n zeros there; not '… arguments…' | MLIRGenAccessCall.cpp |
| 20276 | error | (npuArray) takes the NpuArray to free…npuRead…(npuArray[, array]) takes an NpuArray, and the f16[] to read into…(npuArray, array[, at[, from[, count]]]) takes an NpuArray and an f16[], and where to write in the first, from where in the second and how many | MLIRGenAccessCall.cpp |
| 20277 | error |  takes an NpuArray (made by npuArray) first, not '…' | MLIRGenAccessCall.cpp |
| 20278 | error |  copies between an 'NpuArray' and an f16[] or Float16Array, not a '…' | MLIRGenAccessCall.cpp |
| 20279 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20280 | error | 's elements are numbers (number, float, int, ...), not '…' | MLIRGenAccessCall.cpp |
| 20281 | error | , of … KB at most | MLIRGenAccessCall.cpp |
| 20282 | error | () takes no arguments | MLIRGenAccessCall.cpp |
| 20283 | error | (d) takes the block's dimension, a constant: 0 (x), 1 (y) or 2 (z) | MLIRGenAccessCall.cpp |
| 20284 | error | print in a kernel prints numbers, booleans and literal text (`print("x =", x)`, not a string made in the kernel): '…' is the CPU's | MLIRGenAccessCall.cpp |
| 20285 | error |  returns an object of '…', a class the GPU's results cannot be made of (a class of this program's) | MLIRGenAccessCall.cpp |
| 20286 | error |  returns an object of the abstract class '…': the results are made as objects of the class it returns | MLIRGenAccessCall.cpp |
| 20287 | error |  returns an object of '…', which '…' extends: the results are made as objects of the class it returns, and a subclass's object would lose its own fields | MLIRGenAccessCall.cpp |
| 20288 | error |  returns an object of '…', whose field '…?…' is not a number, an integer, a float, a boolean or a tuple of those: the GPU copies the results' fields | MLIRGenAccessCall.cpp |
| 20289 | error | a @kernel takes an array of an object type whose fields are named: '…[]' | MLIRGenAccessCall.cpp |
| 20290 | error | gpuLaunch: the copies of '…[]' were not made | MLIRGenAccessCall.cpp |
| 20291 | error | (p) takes one argument, whether it is true for the thread | MLIRGenAccessCall.cpp |
| 20292 | error | (v, …gpuShuffle…lane…gpuShuffleXor…mask…delta…) takes the value and an int | MLIRGenAccessCall.cpp |
| 20293 | error | 's value is a number of 4 or 8 bytes (number, float, int, ...), not '…' | MLIRGenAccessCall.cpp |
| 20294 | error | Atomics.… does not take a Uint8ClampedArray (JavaScript's does not either): use a Uint8Array | MLIRGenAccessCall.cpp |
| 20295 | error | Atomics.… on an array takes an array of numbers or of integers, not of '…' | MLIRGenAccessCall.cpp |
| 20296 | error | Atomics.… takes … arguments: …(array, index)…(array, index, value)…(array, index, expectedValue, replacementValue) | MLIRGenAccessCall.cpp |
| 20297 | error | Atomics.… takes an array of integers, not of '…' | MLIRGenAccessCall.cpp |
| 20298 | error | splice with spread items needs its start and delete count as arguments of their own | MLIRGenAccessCall.cpp |
| 20299 | error | …'…' is part of the garbage collector, which -mm=… does not have; it needs -mm=gc, as does WeakRef, which is built on it | MLIRGenAccessCall.cpp |
| 20300 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20301 | error | (text made at run time) | MLIRGenAccessCall.cpp |
| 20302 | error | Call constructor: can't resolve values of all parameters | MLIRGenAccessCall.cpp, MLIRGenClasses.cpp |
| 20303 | error | Call Constructor: can't find constructor | MLIRGenAccessCall.cpp |
| 20304 | error | Class constructor is not accessible | MLIRGenAccessCall.cpp |
| 20305 | error | a C++ destructor (@…) can't be called: release the object the way …the C++ library does | MLIRGenAccessCall.cpp |
| 20306 | error | calling an extension function given as a value is not supported: call it on its object | MLIRGenAccessCall.cpp |
| 20307 | error | not supported function type | MLIRGenAccessCall.cpp |
| 20308 | error | Generic class '…' is missing type arguments  | MLIRGenAccessCall.cpp |
| 20309 | error | Can't find class  | MLIRGenAccessCall.cpp, MLIRGenClasses.cpp |
| 20310 | error | 'new' on a value of type '…' is not supported: its class is known at run time only; give it a class type ('typeof C') | MLIRGenAccessCall.cpp |
| 20311 | error | 'new Promise(executor)' is not supported: a promise is the value it settles with. Write an async function that returns the value, or throws | MLIRGenAccessCall.cpp |
| 20312 | error | '…' is a namespace, not a class: 'new' needs a class | MLIRGenAccessCall.cpp |
| 20313 | error | 'new' on a value of type '…' is not supported: it is not a class | MLIRGenAccessCall.cpp |
| 20314 | error | Call new instance: can't resolve values of all parameters | MLIRGenAccessCall.cpp |
| 20315 | error | a spread of a dictionary needs the default library's '…', which is not there | MLIRGenAccessCall.cpp |
| 20316 | error | a spread into a dictionary of a value of type '…' is not supported | MLIRGenAccessCall.cpp |
| 20317 | error | a field of '…' has no name a dictionary can hold | MLIRGenAccessCall.cpp |
| 20318 | error | an object literal that makes a dictionary (a key known only at run time, or a dictionary spread into it) can hold only properties and spreads | MLIRGenAccessCall.cpp |
| 20319 | error | a key known only at run time makes a dictionary, the default library's '…', which is not there | MLIRGenAccessCall.cpp |
| 20320 | error | a key a dictionary can't hold | MLIRGenAccessCall.cpp |
| 20321 | error | count of fields (…) in destination is not matching to '…' | MLIRGenCast.cpp |
| 20322 | error | element … of '…' is not in tuple '…' | MLIRGenCast.cpp |
| 20323 | warning | field … can't be found in tuple '…' | MLIRGenCast.cpp |
| 20324 | error | an object whose '…' is an accessor can't be given to a type literal, where '…' is a field its accessors would not be called through: declare the type as an interface | MLIRGenCast.cpp |
| 20325 | error | field … can't be found in tuple '…' | MLIRGenCast.cpp |
| 20326 | error | a tuple element of type 'never' can't hold a value: '…' to '…' | MLIRGenCast.cpp |
| 20327 | error | an object literal whose methods use variables of the function around it can't be copied to '…': its methods would lose them. Declare that type as an interface, which takes the object itself | MLIRGenCast.cpp |
| 20328 | error | Not supported type in throw | MLIRGenCast.cpp, MLIRGenStatements.cpp |
| 20329 | error | structuredClone of … is not supported (…) | MLIRGenCast.cpp |
| 20330 | error | constructor can't be found | MLIRGenCast.cpp |
| 20331 | error | '…' cannot be seen as '…': its field '…' is @ | MLIRGenCast.cpp, MLIRGenClasses.cpp |
| 20332 | error | '…' can't be given to a type literal, where its accessor '…' is a field its accessors would not be called through: declare the type as an interface, or give the class itself | MLIRGenCast.cpp |
| 20333 | error | '…' can't be given to a type literal whose method '…' is its method… under -mm=own… beside fields, or one with a rest parameter…: declare the type as an interface, or give the class itself | MLIRGenCast.cpp |
| 20334 | error | field '…' can't be found …' in interface '…' | MLIRGenCast.cpp |
| 20335 | error | type '…' is not assignable to type '…': a character of a string is s[0] | MLIRGenCast.cpp |
| 20336 | error | an array can't be given for an object of any keys ('…'): declare it as an array, or give an object | MLIRGenCast.cpp |
| 20337 | error | a '…' lives on the GPU and can't be given for '…': gpuLaunch a kernel with it, or gpuRead it into an array | MLIRGenCast.cpp |
| 20338 | error | a '…' can't be given for '…': gpuArray(...) makes one | MLIRGenCast.cpp |
| 20339 | error | an 'NpuArray' lives on the NPU and can't be given for '…': npuRun, npuMatMul and npuLaunch take it, and npuRead reads it into an array | MLIRGenCast.cpp |
| 20340 | error | a '…' can't be given for 'NpuArray': npuArray(...) makes one | MLIRGenCast.cpp |
| 20341 | error | a value of the constructor type '…' is not supported: use the class's type, 'typeof C' | MLIRGenCast.cpp |
| 20342 | error | a value of type '…' can't be given for '…': a namespace has no run-time value | MLIRGenCast.cpp |
| 20343 | error | the namespace '…' is not a value and can't be given for '…'; give one of its members | MLIRGenCast.cpp |
| 20344 | warning | …Cloned object is used: the fields of '…' are copied into a new '…', and a change through either is not seen through the other | MLIRGenCast.cpp |
| 20345 | error | a value of type '…' can't be converted to 'never' | MLIRGenCast.cpp |
| 20346 | error | the @… class '…' cannot be converted to '…' | MLIRGenCast.cpp |
| 20347 | error | type '…' cannot be converted to the @… class '…' | MLIRGenCast.cpp |
| 20348 | error | a @… type has no null; write '… \| null' | MLIRGenCast.cpp |
| 20349 | error | can't cast '…' to '…': a @… class's objects are C++ objects, with no type information | MLIRGenCast.cpp |
| 20350 | error | a reference to … can't be used as a reference to …: what it refers to is laid out otherwise | MLIRGenCast.cpp |
| 20351 | error | can't cast from literal type: '…' to '…' | MLIRGenCast.cpp |
| 20352 | error | can't cast from 'null' to '…' in 'strict null mode' | MLIRGenCast.cpp |
| 20353 | error | the class '…' itself can't be converted to a string | MLIRGenCast.cpp |
| 20354 | error | type '…' can't be cast to interface '…': the interface is not declared | MLIRGenCast.cpp |
| 20355 | error | the class '…' itself can't be given as interface '…': give it an instance, or declare it as `typeof …` or as a constructor type (`new (...args: any[]) => …`) | MLIRGenCast.cpp |
| 20356 | error | type '…' can't be cast to @… interface '…': only a class object can | MLIRGenCast.cpp |
| 20357 | error | type '…' can't be cast to interface '…': it has none of the interface's members | MLIRGenCast.cpp |
| 20358 | error | class '…' has no virtual table yet | MLIRGenCast.cpp |
| 20359 | error | type: … can't be cast to interface …: the interface is not declared | MLIRGenCast.cpp |
| 20360 | error | type: … missing interface:  | MLIRGenCast.cpp |
| 20361 | error | (text made at run time) | MLIRGenCast.cpp |
| 20362 | error | the class '…' is not an array: it can't be given for '…' | MLIRGenCast.cpp |
| 20363 | error | type '…' is not assignable to type '…' | MLIRGenCast.cpp, MLIRGenImpl.h |
| 20364 | error | invalid cast from … to  | MLIRGenCast.cpp |
| 20365 | error | can't cast '…' to '…': the object's fields are not known | MLIRGenCast.cpp |
| 20366 | error | an object literal with methods or accessors cannot be assigned to class '…': a class instance takes its methods from its class; use 'new', or an interface type | MLIRGenCast.cpp |
| 20367 | error | type '…' can't be given for '…': it is none of the union's types | MLIRGenCast.cpp |
| 20368 | error | can't assign '…' to '…' | MLIRGenCast.cpp |
| 20369 | error | can't assign '…' to '…': only one of them is a C variadic function | MLIRGenCast.cpp |
| 20370 | error | invalid cast from … to … as element type … is not base of type  | MLIRGenCast.cpp |
| 20371 | error | type … is not assignable to type  | MLIRGenCast.cpp |
| 20372 | error | type … is not assignable to type …:  | MLIRGenCast.cpp |
| 20373 | error | Cast from 'any' to … is not supported | MLIRGenCast.cpp |
| 20374 | warning | …Cloned object is used: -mm=own copies the object the 'any' holds | MLIRGenCast.cpp |
| 20375 | error | Cast from … to … is not supported | MLIRGenCast.cpp |
| 20376 | error | can't cast '…' to '…': it has no element … of '…', and nothing fills it | MLIRGenCast.cpp |
| 20377 | error | an object can't be given as interface '…' yet: it has an index signature ([key: K]: T). Use a Map, or an interface …of named members | MLIRGenCast.cpp |
| 20378 | error | can't find interface '…' | MLIRGenCast.cpp |
| 20379 | warning | …Cloned object is used. Ensure all types are matching to interface:  | MLIRGenCast.cpp |
| 20380 | error | field ' | MLIRGenCast.cpp |
| 20382 | error | 'k in x' of a value of type 'any' or 'object'…'for...in' or Object.keys of a value of type 'any'…'delete x[k]' of a value of type 'any'…Object.isExtensible, isSealed, isFrozen, preventExtensions, seal or freeze of a value of type 'any'…element access of a value of type 'any' ('x[k]')… is not supported under -mm=own: cast it to its type first | MLIRGenCast.cpp |
| 20383 | error | class '…' is a class of the default library, which a program's class cannot be named as: give it another name | MLIRGenClasses.cpp |
| 20384 | error | @… class '…' cannot have type parameters | MLIRGenClasses.cpp |
| 20385 | error | class '…' cannot be both @… and …abstract…@ | MLIRGenClasses.cpp |
| 20386 | error | class '…' cannot be both @… and …abstract…@…@ | MLIRGenClasses.cpp |
| 20387 | error | @…:  | MLIRGenClasses.cpp, MLIRGenImpl.h |
| 20388 | error | @… is for a method of a @… class returning a struct | MLIRGenClasses.cpp |
| 20389 | error | a method implementing a C++ method (a @… class's, with a body)…a C++ non-virtual method (a @… class's, without @…)… can't take a struct by value yet | MLIRGenClasses.cpp |
| 20390 | error | a method implementing a C++ method (a @… class's, with a body) can't return a struct yet | MLIRGenClasses.cpp |
| 20391 | error | a C++ non-virtual method (a @… class's, without @…) can't return a struct yet | MLIRGenClasses.cpp |
| 20392 | error | on this target a method of a @… class returns a struct in registers by its fields, …which is supported for up to 16 bytes of integers and pointers, not floating-point ones; one …with a destructor or a copy constructor, or of more than 16 bytes, is returned through a …pointer: mark the method @ | MLIRGenClasses.cpp |
| 20393 | error | a method of a @… class returning a struct needs the MSVC ABI, or the Itanium ABI on …x86-64 or AArch64, which return it through a pointer next to 'this' | MLIRGenClasses.cpp |
| 20394 | error | @… is now @…, and a virtual method needs @…(N) | MLIRGenClasses.cpp |
| 20395 | error | class '…' can't extend the @… class '…': it has to be @… too | MLIRGenClasses.cpp |
| 20396 | error | @… is for a @… class | MLIRGenClasses.cpp |
| 20397 | error | @… is for a method of a @… class | MLIRGenClasses.cpp |
| 20398 | error | (text made at run time) | MLIRGenClasses.cpp |
| 20399 | error | @… takes the number of slots, an integer from 0 | MLIRGenClasses.cpp |
| 20400 | error | a C++ destructor (@…) takes no parameters | MLIRGenClasses.cpp |
| 20401 | error | '…' is a virtual method of a base class too: give every parameter …its type, to tell whether this one overrides it | MLIRGenClasses.cpp |
| 20402 | error | the @… class '…' numbers its virtual methods with @…, but where they start isn't known: its base class '…' names its slots with @…(N). Declare the base class's virtual methods with @… too, or give it @…(N) | MLIRGenClasses.cpp |
| 20403 | error | the @… class '…' gives its new virtual methods …both @… and @…(N): number them all with one or the other | MLIRGenClasses.cpp |
| 20404 | error | the @… class '…' has … slots, more than its @…(…) | MLIRGenClasses.cpp |
| 20405 | error | base class '…' is not declared yet | MLIRGenClasses.cpp |
| 20406 | error | '…' is referenced directly or indirectly in its own base expression | MLIRGenClasses.cpp |
| 20407 | error | @… class '…' cannot extend '…' | MLIRGenClasses.cpp |
| 20408 | error | class '…' cannot extend '…': it is @ | MLIRGenClasses.cpp |
| 20409 | error | class cannot extend a class value (…): its class is known at run time only. Take the base as a type parameter, `<T extends new (...args: any[]) => {}>(Base: T)`, and give it the class | MLIRGenClasses.cpp |
| 20410 | error | class cannot extend type:  | MLIRGenClasses.cpp |
| 20411 | error | @… class '…' cannot implement an interface | MLIRGenClasses.cpp |
| 20412 | error | class cannot implement type:  | MLIRGenClasses.cpp |
| 20413 | error | interface '…' is not declared yet | MLIRGenClasses.cpp |
| 20414 | error | type for field accessor '…' must be provided | MLIRGenClasses.cpp |
| 20415 | error | type for abstract field '…' must be provided | MLIRGenClasses.cpp |
| 20416 | error | '@…' cannot be on an abstract field: it has no storage of its own | MLIRGenClasses.cpp |
| 20417 | error | field '…' can't hold the enum '…' itself: use its members, or a 'const' outside the class | MLIRGenClasses.cpp |
| 20418 | error | type for field '…' is not provided, field must have type or initializer | MLIRGenClasses.cpp |
| 20419 | warning | type for field '…' is any | MLIRGenClasses.cpp |
| 20420 | error | (text made at run time) | MLIRGenClasses.cpp |
| 20421 | error | '@…' applies only to a field of a class | MLIRGenClasses.cpp |
| 20422 | error | '@…' is not supported under -mm=rc; use -mm=gc, -mm=own or -mm=none | MLIRGenClasses.cpp |
| 20423 | error | a @… field needs a class type | MLIRGenClasses.cpp |
| 20424 | error | field '…' of @… class '…' must be readonly | MLIRGenClasses.cpp |
| 20425 | error | @… class '…' cannot have a setter | MLIRGenClasses.cpp |
| 20426 | error | class '…' missing 'virtual table' | MLIRGenClasses.cpp |
| 20427 | error | '…' overrides a method whose rest parameter begins at another …parameter: this is supported for arrays only. Begin both at the same one | MLIRGenClasses.cpp |
| 20428 | error | can't instantiate generic method '…' of class '…' with 'any' for an interface | MLIRGenClasses.cpp |
| 20429 | error | class '…' cannot implement @… interface '…': the class is exported or declared | MLIRGenClasses.cpp |
| 20430 | error | accessor type not matching for …:… for interface '…' in class '…' | MLIRGenClasses.cpp |
| 20431 | error | method signature not matching '…:…' for interface '…' in class '…'.… Found method: …: | MLIRGenClasses.cpp |
| 20432 | error | field type not matching for …:… for interface '…' in class '…'. Found field: …: | MLIRGenClasses.cpp |
| 20433 | error | field type not matching for … for interface '…' in class '…' | MLIRGenClasses.cpp |
| 20434 | error | can't find method '…' for interface '…' in class '…' | MLIRGenClasses.cpp |
| 20435 | error | can't find reference for field: … in interface: … for class:  | MLIRGenClasses.cpp |
| 20436 | error | can't find field (or it is inaccessible): … in interface: … for class:  | MLIRGenClasses.cpp |
| 20437 | error | Abstract method '…' is not implemented in '…' | MLIRGenClasses.cpp |
| 20438 | warning | '…' of a declared class has another signature before this one: …the class that implements it exports one function, so only the first is used. …Declare it once, with optional or union parameters | MLIRGenClasses.cpp |
| 20439 | error | Can't use abstract member '…' in non-abstract class '…' | MLIRGenClasses.cpp |
| 20440 | error | generic method '…' overrides a base class's generic method, which a call through the base class would not reach: generic methods are not virtual (declare it in an interface to dispatch it) | MLIRGenClasses.cpp |
| 20441 | error | virtual generic methods in class are not allowed | MLIRGenClasses.cpp |
| 20442 | error | this field name is not supported here | MLIRGenClasses.cpp |
| 20443 | error | a parameter property cannot use a binding pattern | MLIRGenClasses.cpp |
| 20444 | error | class '…' can't be used as a value yet | MLIRGenClasses.cpp |
| 20445 | error | the @cpp class '…' can't be used as a value: its objects are made by C++ | MLIRGenClasses.cpp |
| 20446 | error | class '…' of a shared library can't be used as a value: …its functions can't be resolved | MLIRGenClasses.cpp |
| 20447 | error | '…' is not a class, so it can't be a value of '…' | MLIRGenClasses.cpp |
| 20448 | error | class '…' does not extend '…', so it can't be a value of '…' | MLIRGenClasses.cpp |
| 20449 | error | the constructor of class '…' does not take the arguments the constructor of '…' does, so it can't be a value of '…' | MLIRGenClasses.cpp |
| 20450 | error | Cannot create an instance of an abstract class through a value of '…' | MLIRGenClasses.cpp |
| 20451 | error | Expected 0 arguments, but got  | MLIRGenClasses.cpp |
| 20452 | error | Cannot create an instance of an abstract class through a value of '…': '…' is abstract | MLIRGenClasses.cpp |
| 20453 | error | Cannot create an instance through a value of '…': the constructors of '…' and '…' take different arguments | MLIRGenClasses.cpp |
| 20454 | error | Cannot create an instance through a value of '…' | MLIRGenClasses.cpp |
| 20455 | error | can't call '…' of '…' | MLIRGenClasses.cpp |
| 20456 | error | method '…' returns a borrow ('@lends', '@borrows', '@record' or …the result type 'this'), but the method of '…' it overrides does not: under -mm=own a call through '…' takes the result for its own | MLIRGenClasses.cpp |
| 20457 | error | dynamic 'import()' is not supported: use an import declaration | MLIRGenExpressions.cpp |
| 20458 | error | 'new.target' and 'import.meta' are not supported | MLIRGenExpressions.cpp |
| 20459 | error | '#name in obj' is not supported | MLIRGenExpressions.cpp |
| 20460 | error | this kind of expression is not supported here | MLIRGenExpressions.cpp |
| 20461 | error | can't find generic function:  | MLIRGenExpressions.cpp |
| 20462 | error | a yield inside an expression is not supported: the expression's other operands do not survive the generator resuming; assign the yield to a variable first | MLIRGenExpressions.cpp |
| 20463 | error | a yield in a catch block of a generator is not supported: the generator can't resume inside the block's exception handler; keep what the catch needs in a variable and yield after the try statement | MLIRGenExpressions.cpp |
| 20464 | error | the value of yield* is not supported here: only of a generator's, …and not under -mm=own | MLIRGenImpl.h |
| 20465 | error | -mm=own: a value of type '…' sent by next() is kept by the generator, and its callers can't be made to give it up: give the generator's TNext as Shared<…> | MLIRGenExpressions.cpp |
| 20466 | error | unsupported prefix unary operator | MLIRGenExpressions.cpp |
| 20467 | error | unsupported postfix unary operator | MLIRGenExpressions.cpp |
| 20468 | error | a @… type has no identity; compare its fields | MLIRGenExpressions.cpp |
| 20469 | error | 'Object.…' needs the default library's '…', which is not there | MLIRGenExpressions.cpp |
| 20470 | error | 'Object.create' of a prototype is not supported: an object has no prototype here to read the keys it has not got from. Make the object, a class instance or a literal, or give it null for a dictionary of 'any' | MLIRGenExpressions.cpp |
| 20471 | error | 'Object.defineProperty' of what an expression gives is not supported: give it a variable or a field holding the object | MLIRGenExpressions.cpp |
| 20472 | error | 'Object.defineProperty' is supported for a dictionary or an 'any' given a literal descriptor of a 'value' (and 'writable', 'enumerable', 'configurable', which are not kept); a getter, a setter, or another object is not | MLIRGenExpressions.cpp |
| 20473 | error | 'Object.fromEntries' of a value of type '…' is not supported: give it an array of [key, value] pairs | MLIRGenExpressions.cpp |
| 20474 | error | 'Object.assign' into a value of type '…' is not supported: its keys are fixed when it is made; give it a dictionary | MLIRGenExpressions.cpp |
| 20475 | error | 'Object.…' of a dictionary needs the default library's '…' with 'close' and 'closed', which are not there | MLIRGenExpressions.cpp |
| 20476 | error | 'Object.…' of a value of type '…' is not supported: its keys are not known; give it an object or a tuple | MLIRGenExpressions.cpp |
| 20477 | error | gpuLaunch(kernel, [w, h], ...args) or [w, h, d]: a grid has 2 or 3 extents | MLIRGenExpressions.cpp |
| 20478 | error | gpuLaunch's arguments are written out, not spread | MLIRGenExpressions.cpp |
| 20479 | error | Array.from of an array-like object is supported for { length: n } only (its elements, each undefined): give it an array or another iterable | MLIRGenExpressions.cpp |
| 20480 | error | 'Object.…' is not supported: an object has no prototype …here. Its class or its literal decides what it has | MLIRGenExpressions.cpp |
| 20481 | error | 'Object.…' is not supported: an object here keeps no …property descriptors, and its symbol keys are fields as its other keys …are. Read the fields (Object.keys, Object.entries) | MLIRGenExpressions.cpp |
| 20482 | error | a value of type 'any' can't be called under -mm=own: give it a function type | MLIRGenExpressions.cpp |
| 20483 | error | not a function to call: a value of type '…' | MLIRGenExpressions.cpp |
| 20484 | error | 'Symbol.for' takes one argument…'Symbol' takes at most one argument | MLIRGenExpressions.cpp |
| 20485 | error | the description of a symbol must be a constant string: a symbol is known at compile time | MLIRGenExpressions.cpp |
| 20486 | error | Shared.count(handle) takes one argument | MLIRGenExpressions.cpp |
| 20487 | error | Shared.count takes a Shared<T>, not  | MLIRGenExpressions.cpp |
| 20488 | error | Shared.share(value) takes one argument | MLIRGenExpressions.cpp |
| 20489 | error | a kernel makes an array of a constant length (`new Array<number>(16)`, at most 4096) of numbers, integers, floats or booleans: one of a length known only when it runs, or of other elements, needs the CPU's heap | MLIRGenExpressions.cpp |
| 20490 | error | a kernel cannot make a typed array ('…' is made on the CPU's heap): make an array of a constant length, `new Array<float>(16)`, or pass the typed array to the kernel | MLIRGenExpressions.cpp |
| 20491 | error | 'new' on a function is not supported: declare a class with a constructor | MLIRGenExpressions.cpp |
| 20492 | error | new Shared(value) takes one argument | MLIRGenExpressions.cpp |
| 20493 | error | Shared<T> takes one type argument | MLIRGenExpressions.cpp |
| 20494 | error | WeakRef is not supported under -mm=rc; use -mm=gc, -mm=own or -mm=none | MLIRGenExpressions.cpp |
| 20495 | error | new WeakRef(target) takes one argument and one type argument | MLIRGenExpressions.cpp |
| 20496 | error | WeakRef needs a class object | MLIRGenExpressions.cpp |
| 20497 | error | deref() of a value that is no WeakRef | MLIRGenExpressions.cpp |
| 20498 | error | The operand of a 'delete' operator must be a property reference | MLIRGenExpressions.cpp |
| 20499 | error | the operand of a 'delete' operator must be optional | MLIRGenExpressions.cpp |
| 20500 | error | 'delete' of a value this function does not own: under -mm=own only a local or a field that owns its value can be deleted | MLIRGenExpressions.cpp |
| 20501 | error | is not callable | MLIRGenExpressions.cpp |
| 20502 | error | bigint literal '…' is out of range: a bigint is a 64-bit signed integer | MLIRGenExpressions.cpp |
| 20503 | error | 'arguments' in an arrow function is not supported: use a rest parameter, …`(...args) => ...` | MLIRGenExpressions.cpp |
| 20504 | error | 'arguments' can only be used in a function | MLIRGenExpressions.cpp |
| 20505 | error | 'arguments' of a function whose rest parameter is not an array is not supported | MLIRGenExpressions.cpp |
| 20506 | error | can't resolve name:  | MLIRGenExpressions.cpp, MLIRGenImpl.h |
| 20507 | error | '…' is a type here, not a value | MLIRGenExpressions.cpp |
| 20508 | error | a generic class expression is not a value: declare it as a class (`class …C…<T> { ... }`) and use it with its type arguments | MLIRGenExpressions.cpp |
| 20509 | error | can't resolve type for parameter '…', the receiver function has less parameters. | MLIRGenFunctions.cpp |
| 20510 | error | type of parameter '…' is not provided, parameter must have type or initializer, function:  | MLIRGenFunctions.cpp |
| 20511 | warning | type for parameter '…' is any | MLIRGenFunctions.cpp |
| 20512 | error | can't resolve type for parameter '…' | MLIRGenFunctions.cpp |
| 20513 | error | 'Void' can't be used as parameter type | MLIRGenFunctions.cpp |
| 20514 | error | 'Never' can't be used as parameter type | MLIRGenFunctions.cpp |
| 20515 | error | A rest parameter must be of an array type, not '…' | MLIRGenFunctions.cpp |
| 20516 | error | TSLANG_CHECK_DRY_RUN_SKIP: the captures of '…' scanned:…; its dry run finds:… (or other first reads) | MLIRGenFunctions.cpp |
| 20517 | error | TSLANG_CHECK_DRY_RUN_SKIP: '…' was taken as void with no dry run, and its dry run finds …no result…, captures……, fields… | MLIRGenFunctions.cpp |
| 20518 | error | 'return' is not found in function or return type can't be resolved | MLIRGenFunctions.cpp |
| 20519 | error | a member of class '…' reads '…', a local of the function the class is declared in: only the instance members of a class that is not generic can, and only a local declared before the class | MLIRGenFunctions.cpp |
| 20520 | error | '…' is declared again with another signature: a declared function is one external …symbol, so it can't have overloads. Declare it once, with optional or union parameters, or …give each signature a name of its own and bind them with @linkname | MLIRGenFunctions.cpp |
| 20521 | error | can't find return variable | MLIRGenFunctions.cpp |
| 20522 | error | function '…' has more parameters than another declaration of the same name | MLIRGenFunctions.cpp |
| 20523 | error | The 'this' context of type '…' is not assignable to method's 'this' of type '…' | MLIRGenFunctions.cpp |
| 20524 | error | a closure that captures 'this' of the @… class '…' can only be called inside its constructor | MLIRGenFunctions.cpp |
| 20525 | error | 'this' of the @… class '…' is not a value until its constructor returns; read 'this.f' | MLIRGenFunctions.cpp |
| 20526 | error | unsupported generic function reference | MLIRGenGenerics.cpp |
| 20527 | error | can't instantiate specialized arrow function. | MLIRGenGenerics.cpp |
| 20528 | error | generic function should be used in 'const' variable declaration. | MLIRGenGenerics.cpp |
| 20529 | error | can't find information about generic function.  | MLIRGenGenerics.cpp |
| 20530 | error | can't instantiate specialized function from function parameters. | MLIRGenGenerics.cpp |
| 20531 | error | can't instantiate specialized function. | MLIRGenGenerics.cpp |
| 20532 | error | unsupported bound function type:  | MLIRGenGenerics.cpp |
| 20533 | error | loop detected. | MLIRGenGenerics.cpp |
| 20534 | error | not all types could be inferred | MLIRGenGenerics.cpp |
| 20535 | error | can't instantiate '…' with 'any' while it is being instantiated | MLIRGenGenerics.cpp |
| 20536 | error | generic type arguments for '…' cannot be inferred | MLIRGenGenerics.cpp |
| 20537 | error | can't instantiate '…': more than … of its instances are being made at once, one calling the next | MLIRGenGenerics.cpp |
| 20538 | error | '…' calls itself, and its return type is found from its body: declare its return type | MLIRGenGenerics.cpp |
| 20539 | error | can't instantiate specialized function […]. | MLIRGenGenerics.cpp |
| 20540 | error | can't find generic […] function. | MLIRGenGenerics.cpp |
| 20541 | error | -mm=own: '…' makes a '…' that holds '…' (its '…'), which it cannot hold under -mm=own: an element has to be a value, a string, an any or a Shared<T> handle…Map.groupBy…; use 'Object.groupBy'… | MLIRGenGenerics.cpp |
| 20542 | error | can't instantiate type. '…'. Circular initialization is detected. | MLIRGenGenerics.cpp |
| 20543 | error | can't instantiate function. '…' not all generic types can be identified | MLIRGenGenerics.cpp |
| 20544 | error | can't resolve dependencies in namespace | MLIRGenImpl.h, MLIRGenStatements.cpp |
| 20545 | error | the operand of a 'delete' operator cannot be '…', a read-only property of '…' | MLIRGenImpl.h |
| 20546 | error | cannot assign to '…' because it is a read-only property of '…' | MLIRGenImpl.h |
| 20547 | error | cannot assign to '…?…': the fields of a @… type are readonly | MLIRGenImpl.h |
| 20548 | error | Can't resolve variable '…' type | MLIRGenImpl.h, MLIRGenVariables.cpp |
| 20549 | error | variable '…' can't be 'void' type | MLIRGenImpl.h |
| 20550 | error | variable '…' can't be 'never' type without an initializer | MLIRGenImpl.h |
| 20551 | error | variable '…' can't hold the enum '…' itself: use 'const', or its members | MLIRGenImpl.h |
| 20554 | error | variable '…' is referencing generic type.… use 'const' instead of 'let'… | MLIRGenImpl.h |
| 20555 | error | the type of '…' can't be resolved from its value | MLIRGenImpl.h |
| 20556 | error | variable '…' is referencing generic type. | MLIRGenImpl.h |
| 20557 | error | variable '…' of type '…' is not supported: the intersection has no single type | MLIRGenImpl.h |
| 20558 | warning | 'let' does not have initializer, use undefined union type '<type> \| undefined'. | MLIRGenImpl.h |
| 20559 | error | can't resolve type for binding pattern '…', provide default initializer | MLIRGenImpl.h |
| 20560 | error | '@…' takes the names of parameters as strings: '@…("…this…p…")' | MLIRGenImpl.h |
| 20561 | error | '@…' is given twice | MLIRGenImpl.h |
| 20562 | error | '@…' names no parameter: '@…' names those the record borrows | MLIRGenImpl.h |
| 20563 | error | '@…' names no parameter | MLIRGenImpl.h |
| 20564 | error | '@…' names '…', which is not a parameter of this function | MLIRGenImpl.h |
| 20565 | warning | '@…' is ignored on a function with a body | MLIRGenImpl.h |
| 20566 | error | 'return' must have value | MLIRGenImpl.h |
| 20567 | error | can't find return variable, seems your function type has 'void' return type. | MLIRGenImpl.h |
| 20568 | error | cannot find parameter '…' of the type predicate | MLIRGenImpl.h |
| 20569 | error | unsupported switch-case jump operation | MLIRGenImpl.h |
| 20570 | error | Type '…' is not comparable to type '…' | MLIRGenImpl.h |
| 20571 | error | can't apply '-'. Too big value: … | MLIRGenImpl.h |
| 20572 | error | unsupported prefix unary operator on a constant | MLIRGenImpl.h |
| 20573 | error | Private identifier '…' is not declared in the enclosing class | MLIRGenImpl.h |
| 20574 | error | '… in obj' is not supported here: the class '…' can't be named from this place | MLIRGenImpl.h |
| 20575 | error | The right-hand side of an 'in' expression must not be a primitive: '…' | MLIRGenImpl.h |
| 20576 | error | 'k in obj' with a key known only at run time is not supported here: the key must be a constant | MLIRGenImpl.h |
| 20577 | error | 'k in obj' of a union '…' is not supported: only a union of interfaces is | MLIRGenImpl.h |
| 20578 | error | 'k in obj' of a value of type '…' is not supported | MLIRGenImpl.h |
| 20579 | error | the condition has no value | MLIRGenImpl.h |
| 20580 | error | instanceof: … is not a class | MLIRGenImpl.h |
| 20581 | error | instanceof: class '…' is not declared | MLIRGenImpl.h |
| 20582 | error | unsupported RTTI value type  | MLIRGenImpl.h |
| 20583 | error | 'instanceof Object' of a value of type '…' is not supported: it is known from the type only, and this one may or may not be an object | MLIRGenImpl.h |
| 20584 | error | type of instanceOf can't be resolved. | MLIRGenImpl.h |
| 20585 | error | The right-hand side of an 'instanceof' expression must be a class, not '…' | MLIRGenImpl.h |
| 20586 | error | instanceof can't be used with a @… class: its objects are C++ objects, with no type information | MLIRGenImpl.h |
| 20587 | error | instanceof can't be used with the @… class '…': its values have no type information | MLIRGenImpl.h |
| 20589 | error | can't do binary operation on constants: … and … | MLIRGenImpl.h |
| 20590 | error | an optional function-typed interface field can't be assigned through the interface; assign it on the object | MLIRGenImpl.h |
| 20591 | error | indexing a 'Ref<T>' gives a reference to the element; store through it with 'Deref(p[i]) = value' | MLIRGenImpl.h |
| 20592 | error | (text made at run time) | MLIRGenImpl.h |
| 20593 | error | can't assign to '…': it is a constant | MLIRGenImpl.h |
| 20594 | error | array destructuring assignment is not supported for type:  | MLIRGenImpl.h |
| 20595 | error | the rest of a tuple has … element(s), and '…' takes  | MLIRGenImpl.h |
| 20596 | error | the rest of a tuple can only be given to an array, not to '…' | MLIRGenImpl.h |
| 20597 | error | a tuple of type '…' has no element at index  | MLIRGenImpl.h, MLIRGenVariables.cpp |
| 20598 | error | the rest of a value of type '…' can't be taken: give it an object | MLIRGenImpl.h |
| 20599 | error | rest destructuring in an object destructuring assignment is not supported | MLIRGenImpl.h |
| 20600 | error | Binary Operation…can't be applied to different union types. Apply type cast before usage | MLIRGenImpl.h |
| 20601 | error | '+' of two values of type 'any' is not supported: cast one of them to 'number' or 'string' | MLIRGenImpl.h |
| 20602 | error | '==' of '…' and '…' is not supported, both may be null or undefined: use '===' | MLIRGenImpl.h |
| 20603 | error | (text made at run time) | MLIRGenImpl.h |
| 20604 | error | Static field … access on a dynamically-imported class is not supported | MLIRGenImpl.h |
| 20605 | error | Can't find method … in interface '…' | MLIRGenImpl.h |
| 20606 | error | Element access with a non-constant index is not supported on this type; only array types and constant keys (obj["literal"]) can be indexed | MLIRGenImpl.h |
| 20607 | error | a function with a rest parameter of type 'never' can't be called | MLIRGenImpl.h |
| 20608 | error | expected at least … arguments for the rest parameter, but got  | MLIRGenImpl.h |
| 20609 | error | Expected  | MLIRGenImpl.h |
| 20610 | error | argument of type '…' is not assignable to parameter of type '…' | MLIRGenImpl.h |
| 20611 | error | a closure or a bound method can't be used as a plain function pointer: the pointer carries no captured variables and no 'this' | MLIRGenImpl.h |
| 20612 | error | class '…' has no virtual table to set yet | MLIRGenImpl.h |
| 20613 | error | spread source's iterator does not implement the expected 'next(): {value, done}' shape | MLIRGenImpl.h |
| 20614 | error | can't estimate element of array | MLIRGenImpl.h |
| 20615 | error | value is not provided for non-optional type | MLIRGenImpl.h |
| 20616 | error | can't cast array literal element to '…' | MLIRGenImpl.h |
| 20617 | error | unsupported array literal shape | MLIRGenImpl.h |
| 20618 | error | -mm=own: an element of '…' would have two owners as an element of an array; give it an array type | MLIRGenImpl.h |
| 20619 | error | unsupported array spread element type | MLIRGenImpl.h |
| 20620 | error | the method … can't replace the field of the object spread before it, whose methods read the fields after it | MLIRGenImpl.h |
| 20621 | error | can't spread '…': a field's name is not a constant | MLIRGenImpl.h |
| 20622 | error | can't spread the field '…' of '…' | MLIRGenImpl.h |
| 20623 | warning | the method … copied by this spread keeps the old object as its 'this': write the spread first, in a literal given no type | MLIRGenImpl.h |
| 20624 | error | Spread in an object literal is not supported for type:  | MLIRGenImpl.h |
| 20625 | error | unsupported object literal member | MLIRGenImpl.h |
| 20626 | error | a namespace is not a value and can't be stored in a field of an object literal | MLIRGenImpl.h |
| 20627 | error | the name of an object literal member must be a constant | MLIRGenImpl.h |
| 20628 | error | the name of an accessor in an object literal must be a string | MLIRGenImpl.h |
| 20629 | error | type parameter name cannot be empty | MLIRGenImpl.h, MLIRGenTypes.cpp |
| 20630 | error | type alias name cannot be empty | MLIRGenImpl.h |
| 20631 | error | 'import X = require(...)' is not supported | MLIRGenImpl.h |
| 20632 | error | the module of 'require(...)' must be a string literal | MLIRGenImpl.h |
| 20633 | error | the import-equals target is not resolved | MLIRGenImpl.h |
| 20634 | error | this import-equals target is not supported | MLIRGenImpl.h |
| 20635 | error | '…' takes more parameters than the rest parameter it is called …through has | MLIRGenImpl.h |
| 20636 | error | method '…' cannot be both abstract and @ | MLIRGenImpl.h |
| 20637 | error | accessor '…method '…' overrides the @… accessor of '… method of '…' | MLIRGenImpl.h |
| 20638 | error | '@lends' of '…' names  | MLIRGenImpl.h |
| 20639 | error | '@…' of '…' names an argument past the 32nd | MLIRGenImpl.h |
| 20640 | error | 'get' method is not matching 'index' definition | MLIRGenImpl.h |
| 20641 | error | 'set' method is not matching 'index' definition | MLIRGenImpl.h |
| 20642 | error | @… type '…' reaches itself through '…' in the type arguments of '…'; a @… type cannot hold a generic type made from it | MLIRGenImpl.h |
| 20643 | error | @… type '…' contains itself through '…'; a value cannot hold itself | MLIRGenImpl.h |
| 20644 | error | interface method name cannot be empty | MLIRGenImpl.h |
| 20645 | error | generic method '…' in an interface: a type parameter can only be the whole type of a parameter or of the result, not part of one ('T[]', '[A, B]', 'Box<T>') | MLIRGenImpl.h |
| 20646 | warning | …Cloned object is used: -mm=own copies the object of global '…' here, which another global cannot share | MLIRGenImpl.h |
| 20647 | error | an index signature must have exactly one parameter | MLIRGenImpl.h |
| 20648 | error | an index signature parameter can't be optional | MLIRGenImpl.h |
| 20649 | error | an index signature parameter can't be a rest parameter | MLIRGenImpl.h |
| 20650 | warning | …variable … redeclared. Previous declaration:  | MLIRGenImpl.h |
| 20651 | error | conflicting @dllname/@linkname: '…' vs '…' | MLIRGenImpl.h |
| 20652 | error | can't open file:  | MLIRGenImpl.h, MLIRGenModule.cpp |
| 20653 | error | '…' holds the declarations of a shared library, which `import` reads beside the library; the library itself is not there | MLIRGenImpl.h |
| 20654 | error | Type instantiation is excessively deep and possibly infinite | MLIRGenImpl.h |
| 20655 | error | an enum member can't have a numeric name…an enum member's name must be an identifier or a string literal | MLIRGenInterfaces.cpp |
| 20656 | error | enum member '…' must be constant | MLIRGenInterfaces.cpp |
| 20657 | error | Enum member '…' must have initializer | MLIRGenInterfaces.cpp |
| 20658 | error | In an enum with multiple declarations, only one declaration can omit an initializer for its first enum element | MLIRGenInterfaces.cpp |
| 20659 | error | the object has no method '…', an optional method of interface '…': an absent optional method is not supported yet. …Declare it as an optional property ('…?: (...) => ...'), or give the object one | MLIRGenInterfaces.cpp |
| 20660 | error | method '…' of interface '…' can't be found in the object | MLIRGenInterfaces.cpp |
| 20661 | error | interface method could not be resolved for this object | MLIRGenInterfaces.cpp |
| 20662 | error | interface '…' can't extend '…' | MLIRGenInterfaces.cpp |
| 20663 | error | interface '…' cannot extend '…': it is @ | MLIRGenInterfaces.cpp |
| 20664 | error | @… interface '…' cannot extend '…': it is not @ | MLIRGenInterfaces.cpp |
| 20665 | error | type '…' recursively references itself as a base type | MLIRGenInterfaces.cpp |
| 20666 | error | interface cannot extend type:  | MLIRGenInterfaces.cpp |
| 20667 | error | @… interface '…' cannot have type parameters | MLIRGenInterfaces.cpp |
| 20668 | error | @… interface '…' cannot be  | MLIRGenInterfaces.cpp |
| 20669 | error | @… interface '…' can only have fields | MLIRGenInterfaces.cpp |
| 20670 | error | field '…' of @… interface '…' must be readonly | MLIRGenInterfaces.cpp |
| 20671 | error | field '…' of @… interface '…' cannot be optional | MLIRGenInterfaces.cpp |
| 20672 | error | an index signature parameter can't be of type '…': give it 'string', 'number' or 'symbol' (for a set of keys, use a mapped type, `{ [K in Keys]: T }`) | MLIRGenInterfaces.cpp |
| 20673 | error | unsupported interface member | MLIRGenInterfaces.cpp |
| 20674 | error | computed method/property name must be a string | MLIRGenInterfaces.cpp |
| 20675 | error | JSX with the default library's factory is not supported under -mm=own (an element keeps its children): declare a typed factory of your own, `function h(...)` | MLIRGenJsx.cpp |
| 20676 | error | the JSX factory '…' can't be found: declare it, or name another with `/** @jsx name */`, "jsxFactory" or --jsx-factory | MLIRGenJsx.cpp |
| 20677 | error | the automatic JSX runtime ("jsx": "react-jsx", `@jsxRuntime automatic`) is not supported: an element is a call of the JSX factory ("jsx": "react", "jsxFactory") | MLIRGenJsx.cpp |
| 20678 | error | the JSX … '…' is not a name or a dotted name | MLIRGenJsx.cpp |
| 20679 | error | a JSX node of this kind can't be compiled | MLIRGenJsx.cpp |
| 20680 | error | the class of '…' is not declared | MLIRGenMemberTable.cpp |
| 20681 | error | 'constructor' is compared with the name of a class only | MLIRGenMemberTable.cpp |
| 20682 | error | reading a method through a key moves the object under -mm=own; the key set includes '…' | MLIRGenMemberTable.cpp |
| 20683 | error | a method can't be written through a key: the key set includes '…' | MLIRGenMemberTable.cpp |
| 20688 | error | '…' holds the declarations of a shared library, which `import` reads beside the library; the library itself is not there | MLIRGenModule.cpp |
| 20689 | error | unable to find target for triple '…':  | MLIRGenModule.cpp |
| 20690 | error | unable to create target machine for triple '…' | MLIRGenModule.cpp |
| 20691 | error | target triple '…' has …-bit pointers but a …-bit architecture; this ABI is not supported | MLIRGenModule.cpp |
| 20692 | error | failed statement | MLIRGenModule.cpp |
| 20693 | error | the built-in '…' is not a value: only 'Symbol(...)', 'Symbol.for(...)' and its well-known keys ('Symbol.iterator') are supported | MLIRGenModule.cpp |
| 20694 | error | module verification error | MLIRGenModule.cpp |
| 20695 | error | (text made at run time) | MLIRGenModule.cpp |
| 20696 | error | shared library '…' is built for …, but this program targets  | MLIRGenModule.cpp |
| 20697 | error | shared library '…' has no declarations beside it ('…'): build it again with this tslang, which writes them | MLIRGenModule.cpp |
| 20698 | error | '…' is not the declarations of shared library '…' (tslang writes them when it builds the library) | MLIRGenModule.cpp |
| 20699 | warning | shared library '…' was built with -mm=…, this module with -mm=…. Objects crossing between them are never reclaimed. | MLIRGenModule.cpp |
| 20700 | error | shared library '…' links its own garbage collector (the static gc.lib). Objects crossing between it and this module can be freed while still in use. Rebuild it with tslang --emit=dll, which links gc.dll. | MLIRGenModule.cpp |
| 20701 | warning | shared library '…' declares nothing ('…' lists no module) | MLIRGenModule.cpp |
| 20702 | error | shared library '…' was built by an older tslang (its classes have no member tables): build it again with this tslang | MLIRGenModule.cpp |
| 20703 | error | the module of 'export ... from' must be a string literal | MLIRGenModule.cpp |
| 20704 | error | 'export =' is not supported…'export default <expression>' is not supported here: only at a file's top level | MLIRGenStatements.cpp |
| 20705 | error | this kind of statement is not supported | MLIRGenStatements.cpp |
| 20706 | error | 'with' over a value of type '…' is not supported: which names in it are its properties is known from its type only; give it a class, an interface or an object type | MLIRGenStatements.cpp |
| 20707 | error | next() of a generator typed Generator<T, TReturn> that returns a value of a TReturn other than T: next() gives `{ value: T }`, which has no place for it - return it as a T, or yield it | MLIRGenExpressions.cpp |
| 20708 | error | No return value | MLIRGenStatements.cpp |
| 20709 | error | the type of the value 'for...in' walks is not known | MLIRGenStatements.cpp |
| 20710 | error | 'for...in' of a value of type '…' is not supported under -mm=own: the keys are those of the object it holds, known at run time only | MLIRGenStatements.cpp |
| 20711 | error | A 'continue' statement can only jump to a label of an enclosing statement | MLIRGenStatements.cpp |
| 20712 | error | A 'break' statement can only jump to a label of an enclosing statement | MLIRGenStatements.cpp |
| 20713 | error | -mm=own: a value of type '…' returned through a finally block that yields is not supported yet: return it after the try statement, or yield it | MLIRGenStatements.cpp |
| 20714 | error | Not supported type in catch | MLIRGenStatements.cpp |
| 20715 | error | 'import("...")' types are not supported: import the type with an import declaration | MLIRGenTypes.cpp |
| 20716 | error | JSDoc type syntax ('?T', 'T!', '*', ...) is not supported: write the TypeScript type | MLIRGenTypes.cpp |
| 20717 | error | this kind of type is not supported | MLIRGenTypes.cpp |
| 20718 | error | infer can be used in Conditional Type only | MLIRGenTypes.cpp |
| 20719 | error | unsupported type name | MLIRGenTypes.cpp |
| 20720 | warning | …Type … does not satisfy the constraint …. | MLIRGenTypes.cpp |
| 20721 | error | (text made at run time) | MLIRGenTypes.cpp |
| 20722 | error | QualifiedName … is not namespace | MLIRGenTypes.cpp |
| 20723 | error | generic type … can't be found | MLIRGenTypes.cpp |
| 20724 | error | can't take keyof | MLIRGenTypes.cpp |
| 20725 | error | can't take keyof:  | MLIRGenTypes.cpp |
| 20726 | error | unsupported type operator | MLIRGenTypes.cpp |
| 20727 | error | indexing a type by 'string' is not supported; use a literal key | MLIRGenTypes.cpp |
| 20728 | error | indexed access is not supported on type:  | MLIRGenTypes.cpp |
| 20729 | error | mapped type key remapping produced a non-literal name | MLIRGenTypes.cpp |
| 20730 | error | a mapped type's 'as' clause is not supported here: its keys and their remapped names are not both a union, or both a single name | MLIRGenTypes.cpp |
| 20731 | warning | mapped type is empty for constrain:  | MLIRGenTypes.cpp |
| 20732 | error | a computed property name must be a constant (a literal, or a `const` holding one), or a well-known symbol | MLIRGenTypes.cpp |
| 20733 | error | a binding pattern cannot be used as a field name | MLIRGenTypes.cpp |
| 20734 | error | not supported name | MLIRGenTypes.cpp |
| 20735 | error | a literal type must be a constant | MLIRGenTypes.cpp |
| 20736 | error | generic method '…' in a type literal is not supported yet: declare it in an interface | MLIRGenTypes.cpp |
| 20737 | error | a generic construct signature in a type literal is not supported yet: …declare it in an interface | MLIRGenTypes.cpp |
| 20738 | error | a generic call signature in a type literal is not supported yet: …declare it in an interface | MLIRGenTypes.cpp |
| 20739 | error | a get accessor in a type literal needs a return type | MLIRGenTypes.cpp |
| 20740 | error | a set accessor in a type literal needs one parameter with a type | MLIRGenTypes.cpp |
| 20741 | error | this kind of member is not supported in a type literal | MLIRGenTypes.cpp |
| 20742 | warning | Intersection can't be resolved. | MLIRGenTypes.cpp |
| 20743 | error | unsupported literal type | MLIRGenTypes.cpp |
| 20744 | error | a rest element must be of an array type, not '…' | MLIRGenTypes.cpp |
| 20745 | error | type of variable '…' is not valid | MLIRGenVariables.cpp |
| 20746 | error | a method of a primitive value can't be stored in '…'; call it, keep it in a local 'const', or wrap it in an arrow function | MLIRGenVariables.cpp |
| 20747 | error | a namespace is not a value and can't be stored in '…'; use 'import … = <namespace>' for another name of it | MLIRGenVariables.cpp |
| 20748 | error | Array Binding Pattern: spread is not implemented for type:  | MLIRGenVariables.cpp |
| 20749 | error | Array Binding Pattern: not implemented for type:  | MLIRGenVariables.cpp |
| 20750 | error | an array pattern ('[a, b] = ...') of a value of type '…' is not supported: give it an array, a tuple or an iterable | MLIRGenVariables.cpp |
| 20751 | error | Array Binding Pattern: unsupported element | MLIRGenVariables.cpp |
| 20752 | error | a numeric property name can't be read from a value of type '…' | MLIRGenVariables.cpp |
| 20753 | error | the rest element of an object pattern can't take the rest of an array: …use an array pattern, `[a, ...b]` | MLIRGenVariables.cpp |
| 20754 | error | the rest of a value of type '…' can't be taken: its fields are known at run time only; cast it to an object type first | MLIRGenVariables.cpp |
| 20755 | error | the rest of a value of type '…' can't be taken: narrow it to one of its types first | MLIRGenVariables.cpp |
| 20756 | error | variable '…' is used before being assigned | MLIRGenVariables.cpp |
| 20757 | error | a destructuring declaration must have an initializer | MLIRGenVariables.cpp |
| 20758 | error | type of variable '…' is not provided, variable must have type or initializer | MLIRGenVariables.cpp |
| 20759 | error | initializers are not allowed in ambient contexts, except a string or numeric literal of a 'const' with no type | MLIRGenVariables.cpp |
| 20760 | error | the type '…' is not a value: it can't be stored in '…' | MLIRGenVariables.cpp |
| 20761 | error | '…' is a local of the function a class is declared in, read by code of the class that runs out of that function (a static block, a run-time computed member name): a class can't capture yet | MLIRGenVariables.cpp |
| 20762 | error | type alias '…' circularly references itself; use an interface or a class for a recursive type | MLIRGenVariables.cpp |
| 20763 | error | type alias '…' that names itself is declared twice with different types | MLIRGenVariables.cpp |
| 20764 | error | can't find class: …  | MLIRGenVariables.cpp |
| 20765 | error | can't find interface: …  | MLIRGenVariables.cpp |
| 20766 | error | can't find type by name:  | MLIRGenVariables.cpp |
| 20767 | error | 'super' can only be used in a class that extends another | MLIRGenVariables.cpp |
| 20768 | error | '…' is lent to '…a function…', which may run a closure that gives '…' a new value; -mm=own cannot prove it outlives the call | OwnershipInferenceBorrowers.cpp |
| 20769 | error | '…' is lent to '…a function…', but is given a new value before the call takes it; -mm=own cannot prove it outlives the call | OwnershipInferenceBorrowers.cpp |
| 20770 | error | -mm=own: an object literal that borrows what its arrows capture can't outlive this function | OwnershipInferenceClosures.cpp |
| 20771 | error | a view of an array borrows its elements, but something that may free one runs while the view is still read; read the view first, or copy it | OwnershipInferenceClosures.cpp |
| 20772 | error | an element taken out of a rest parameter is the caller's: -mm=own lets a function take one only when it keeps what it takes; read it by its index instead | OwnershipInferenceClosures.cpp |
| 20773 | error | '…' would give an element of type '…' a second owner, which -mm=own cannot do; hold the elements as 'Shared<…>' | OwnershipInferenceClosures.cpp, OwnershipInferenceDiagnostics.cpp |
| 20774 | warning | -mm=own counts this object here (--own-fallback=count): the cell of a variable a closure that escapes shares with the function that declared it | OwnershipInferenceClosures.cpp |
| 20775 | warning | -mm=own counts this object here (--own-fallback=count): a captured parameter that is assigned holds a count of its value | OwnershipInferenceClosures.cpp |
| 20776 | warning | -mm=own counts this object here (--own-fallback=count): a closure stores or returns the value of a variable it captured | OwnershipInferenceDiagnostics.cpp |
| 20777 | warning | -mm=own counts this object here (--own-fallback=count): an object literal holds values this function does not own | OwnershipInferenceDiagnostics.cpp |
| 20778 | error | this value…a value…'…'… takes a second reference; -mm=own cannot prove a move or a borrow here yet | OwnershipInferenceDiagnostics.cpp |
| 20779 | error | a method read through an interface cannot be stored or returned under -mm=own yet: call it where it is read, or take the method from the class | OwnershipInferenceDiagnostics.cpp |
| 20780 | error | '…' returns a borrow of its argument on some paths and another value on others; -mm=own cannot tell its callers whether they own the result | OwnershipInferenceDiagnostics.cpp |
| 20781 | error | a closure that escapes owns what it captures, but -mm=own cannot move  | OwnershipInferenceDiagnostics.cpp |
| 20782 | error | '…this value | OwnershipInferenceDiagnostics.cpp |
| 20783 | error | '…' is a parameter and cannot be assigned under -mm=own yet | OwnershipInferenceDiagnostics.cpp, OwnershipInferencePass.cpp |
| 20784 | error | '…' owns nothing under -mm=own (it is declared without a value, or in a catch or finally clause), so it cannot be given a new value here | OwnershipInferenceDiagnostics.cpp |
| 20785 | error | this value…a value…'…'… is merged from several branches (`?:`, `&&`, `\|\|`, `??`, a loop); -mm=own cannot prove which one owns it yet | OwnershipInferenceDiagnostics.cpp |
| 20786 | error | '…' borrows the global '…', but -mm=own cannot prove the global keeps its value while '…' is used: a call or an assignment may overwrite it | OwnershipInferenceDiagnostics.cpp |
| 20787 | error | '…' borrows the global '…' and cannot be stored, returned or captured | OwnershipInferenceDiagnostics.cpp |
| 20788 | error | a value that borrows a captured variable cannot be stored, returned or captured | OwnershipInferenceDiagnostics.cpp |
| 20789 | error | '…' borrows a captured variable and cannot be stored, returned or captured | OwnershipInferenceDiagnostics.cpp |
| 20790 | error | an object literal that holds a value it owns is moved only into a local or returned as it is; -mm=own cannot move it here yet | OwnershipInferenceDiagnostics.cpp |
| 20791 | error | '…' is moved here on some paths only; -mm=own cannot release it on the others yet | OwnershipInferenceDiagnostics.cpp |
| 20792 | error | a … in a union with  | OwnershipInferenceDiagnostics.cpp |
| 20793 | error |  is given to '…a function…', which keeps it, but -mm=own cannot move it here: this function does not own it | OwnershipInferenceDiagnostics.cpp |
| 20794 | error | ownership cycle: … is moved into …, …a place in itself…inside an object it already owns…; -mm=own cannot free a cycle | OwnershipInferenceDiagnostics.cpp |
| 20795 | error | a value is used here after it was moved…'…' is used here after its value was moved | OwnershipInferenceDiagnostics.cpp |
| 20796 | error | '…' is used here after its value was moved | OwnershipInferenceDiagnostics.cpp |
| 20797 | error | '…' is moved inside a loop but was made outside it; only a borrow could do that, and -mm=own cannot prove one yet | OwnershipInferenceDiagnostics.cpp |
| 20798 | error | this value…a value…'…'… is used here after the value it borrows is released or overwritten | OwnershipInferenceDiagnostics.cpp |
| 20799 | error | a value that borrows '…' is used here after '…' is released or overwritten…'…' borrows '…' but is used here after '…' is released or overwritten | OwnershipInferenceDiagnostics.cpp |
| 20800 | error | '…' borrows '…' but is used here after '…' is released or overwritten | OwnershipInferenceDiagnostics.cpp |
| 20801 | error | '……' is a @… field and …the call…'…'… may free objects; the call could free the object it runs on | OwnershipInferenceDiagnostics.cpp |
| 20802 | error | a value that borrows … is used here after it may be released or overwritten…'…' borrows … but is used here after it may be released or overwritten | OwnershipInferenceDiagnostics.cpp |
| 20803 | error | '…' borrows … but is used here after it may be released or overwritten | OwnershipInferenceDiagnostics.cpp |
| 20804 | error | '…' borrows … and cannot be assigned; -mm=own cannot prove that yet | OwnershipInferenceDiagnostics.cpp |
| 20805 | error | '…' is moved here, but it is given a value it borrows elsewhere; -mm=own cannot tell whether it owns what it holds | OwnershipInferenceDiagnostics.cpp |
| 20806 | error | a value that borrows … cannot be stored, returned or captured…'…' borrows … and cannot be stored, returned or captured | OwnershipInferenceDiagnostics.cpp |
| 20807 | error | '…' borrows … and cannot be stored, returned or captured | OwnershipInferenceDiagnostics.cpp |
| 20808 | error | '…' is moved here while another read of it still borrows it; a borrowed value cannot be moved | OwnershipInferenceDiagnostics.cpp |
| 20809 | error | '…' is moved here while '…' borrows it; a borrowed value cannot be moved | OwnershipInferenceDiagnostics.cpp |
| 20810 | error | this value…a value…'…'… borrows a temporary and cannot be stored, returned or captured…this value…a value that borrows '…'…' borrows '…this value…' cannot…' and cannot… be stored, returned or captured | OwnershipInferenceDiagnostics.cpp |
| 20811 | error | this value…a value that borrows '…'…' borrows '…this value…' cannot…' and cannot… be stored, returned or captured | OwnershipInferenceDiagnostics.cpp |
| 20812 | error | '…' borrows '…' and cannot be assigned; -mm=own cannot prove that yet | OwnershipInferenceDiagnostics.cpp |
| 20813 | error | a closure that escapes owns what it captures, but -mm=own cannot move this variable into it:  | OwnershipInferenceDiagnostics.cpp |
| 20814 | error | '…' is captured by a closure that escapes, and is still used here | OwnershipInferenceDiagnostics.cpp |
| 20815 | error | '…' borrows '…', which it captures, but runs here after '…' is released | OwnershipInferenceDiagnostics.cpp |
| 20816 | error | '…' is captured by a closure, but -mm=own cannot tell who owns its value here | OwnershipInferenceDiagnostics.cpp |
| 20817 | warning | -mm=own lets this value leave the generator whose variable it reads (--own-fallback=count), as -mm=rc does: it must not be used after the generator is gone | OwnershipInferenceDiagnostics.cpp |
| 20818 | error | a value that reads a variable of the generator it was made in cannot leave the generator: -mm=own has it borrow the variable. It can be called, kept in a variable of the generator, or given to a function that does not keep it | OwnershipInferenceDiagnostics.cpp |
| 20819 | error | '…' is a captured parameter and cannot be assigned under -mm=own: its value is the caller's | OwnershipInferenceDiagnostics.cpp |
| 20820 | warning | (text made at run time) | OwnershipInferenceDiagnostics.cpp |
| 20821 | error | the value read from '…' is kept where its end at an assignment of '…' cannot be checked; -mm=own cannot prove it outlives the global's value | OwnershipInferenceGlobalReads.cpp |
| 20822 | error | a value read out of the global '…' is lent to a call that may release or overwrite it; -mm=own cannot prove it outlives the call | OwnershipInferenceGlobalReads.cpp, OwnershipInferencePass.cpp, OwnershipSignatureGlobals.cpp |
| 20823 | warning | -mm=own counts this object here (--own-fallback=count); a cycle through it is never freed | OwnershipInferencePass.cpp |
| 20824 | error | (text made at run time) | OwnershipInferencePass.cpp |
| 20825 | error | -mm=own cannot count this value here, even with --own-fallback=count | OwnershipInferencePass.cpp |
| 20826 | error | (text made at run time) | OwnershipInferencePass.cpp |
| 20827 | error | '…' is read through an interface, and '…' fills it with a getter, whose new value -mm=own frees only where it is read: it cannot be returned, kept or outlive its block; read the field where it is used | OwnershipInferencePass.cpp |
| 20828 | error | closures that capture a variable are not supported by -mm=own here yet | OwnershipInferencePass.cpp |
| 20829 | error | a parameter cannot be assigned under -mm=own yet | OwnershipInferencePass.cpp |
| 20830 | error | an Opaque only borrows what it points at, and nothing else keeps this object under -mm=own: keep the object in a variable first | OwnershipInferencePass.cpp |
| 20831 | error | the @… field '……' cannot own a new object; it would be freed at once | OwnershipInferencePass.cpp |
| 20832 | error | 'delete' is not supported by -mm=own yet | OwnershipInferencePass.cpp |
| 20833 | warning | -mm=own counts this object here (--own-fallback=count): it is lent by the call that returns it, and is still used after what lends it may be released or overwritten; a cycle through it is never freed | OwnershipInferencePass.cpp |
| 20834 | warning | -mm=own counts this object here and holds it until it is read again or the function returns (--own-fallback=count): it is read out of a place that may be released or overwritten while it is still used; a cycle through it is never freed | OwnershipInferencePass.cpp |
| 20835 | warning | -mm=own counts this object here…; a cycle through it is never freed | OwnershipInferencePass.cpp, OwnershipSignatureFieldTakes.cpp |
| 20836 | error | a value that borrows what it holds and owns nothing (a tuple that holds a borrow) meets a value that owns a block here; -mm=own cannot release them alike | OwnershipInferenceRecords.cpp |
| 20837 | error | the initializer of global '…' takes a second reference; -mm=own cannot prove a move or a borrow here yet | OwnershipSignatureGlobals.cpp |
| 20838 | warning | -mm=own counts this object here (--own-fallback=count); a cycle through it is never freed | OwnershipSignatureGlobals.cpp |
| 20839 | error | the initializer of global '…' reads a value another owner keeps; -mm=own cannot make a global a second owner | OwnershipSignatureGlobals.cpp |
| 20840 | warning | -mm=own counts this object here (--own-fallback=count); a cycle through it is never freed | OwnershipSignatureGlobals.cpp |
| 20841 | error | the initializer of global '…' holds the result of '…', which borrows its argument; a global cannot hold a borrow under -mm=own | OwnershipSignatureGlobals.cpp |
| 20842 | error | the initializer of global '…' gives '…' a value it keeps, but -mm=own cannot move it there | OwnershipSignatureGlobals.cpp |
| 20843 | error | '@…' of '…' names …, but its body keeps for good  | OwnershipSignatureKeepers.cpp |
| 20844 | error |  keeps … for good, but -mm=own cannot make every caller make it immortal: the function is called through a value | OwnershipSignatureKeepers.cpp |
| 20845 | error |  keeps … for good, but -mm=own cannot tell its callers in other modules; '@…' would say it in its signature | OwnershipSignatureKeepers.cpp |
| 20846 | error | the functions this call may reach do not all keep the same arguments for good; -mm=own cannot make what it passes immortal | OwnershipSignatureKeepers.cpp |
| 20847 | error | -mm=own cannot make the value … immortal here: it is not made here, nor a parameter | OwnershipSignatureKeepers.cpp |
| 20848 | error | '…' cannot say both '@…' and '@…': its caller owns a result that borrows, and nothing of one it is lent | OwnershipSignaturePass.cpp |
| 20849 | error | '@…' of '…' says its result is a borrowing record, but no '@…' names what it borrows | OwnershipSignaturePass.cpp |
| 20850 | error | '…' returns 'this', so it lends 'this' alone: '@…' cannot name another parameter, nor '@…' be said | OwnershipSignaturePass.cpp |
| 20851 | error | '…' has the result type 'this', but its body returns something else than the object it is called on, on some path; -mm=own takes 'this' for that object | OwnershipSignaturePass.cpp |
| 20852 | error | '…' returns a borrow of …, which it has to say with '@…' | OwnershipSignaturePass.cpp |
| 20853 | error | '@…' of '…' names …, but its body does not return a borrow of it | OwnershipSignaturePass.cpp |
| 20854 | error | '@…' of '…' names …, but its body returns a borrow of  | OwnershipSignaturePass.cpp |
| 20855 | error | '@…' of '…' names …, but its body keeps  | OwnershipSignaturePass.cpp |
| 20856 | error | '…' keeps …, which it has to say with '@…' | OwnershipSignaturePass.cpp |
| 20857 | error | '…' returns a tuple that borrows … and owns nothing, which -mm=own cannot tell another module yet | OwnershipSignaturePass.cpp |
| 20858 | error | '@…' of '…' says its result is a record that borrows …, but its body returns a borrow of it as it is | OwnershipSignaturePass.cpp |
| 20859 | error | '…' returns a record that borrows …, which another module can learn only from '@…' beside its '@…' | OwnershipSignaturePass.cpp |
| 20860 | error | '@…' of '…' names …, but it returns neither a generator whose state borrows its arguments nor a value of its own | OwnershipSignaturePass.cpp |
| 20861 | error | '@…' of '…' names …, but the state it makes borrows  | OwnershipSignaturePass.cpp |
| 20862 | error | '…' overrides '…', and has to say the same '@…', '@…', '@…' and '@…' | OwnershipSignaturePass.cpp |
| 20863 | error | -mm=own cannot make a WeakRef to a '…' in a program that shares what may hold one with another thread: a weak count is not atomic | OwnershipSignaturePass.cpp |
| 20864 | error | -mm=own: the vtable of a record that borrows its fields can't be given the box's own type tag | OwnershipSignatureRecords.cpp |
| 20865 | error | ownership: this slot is released but never retained | OwnershipVerifierPass.cpp |
| 20866 | error | ownership: this slot takes a reference that some path out of the function never gives back | OwnershipVerifierPass.cpp |
| 20867 | error | can't cast function type …[…] to type …[…] | TypeScriptOps.cpp |
| 20868 | error | must have at least one operation in unwind destination | TypeScriptOps.cpp |
| 20869 | error | '__read_held_object' takes the type of its result, an interface value and a function's name | MLIRGenCast.cpp |
| 20870 | error | '__read_held_object' takes an interface value, not one of type '…' | MLIRGenCast.cpp |
| 20871 | error | Constructor of class '…' is …private…protected… and only accessible within the class declaration | MLIRGenAccessCall.cpp |
| 20872 | error | duplicate parameter name '…' | MLIRGenFunctions.cpp |
| 20873 | error | a function whose parameters have a default value, a rest or a pattern can't …have a "use strict" directive | MLIRGenFunctions.cpp |
| 20874 | error | '…' is declared by let, const or class in this block already: a var can't …declare it again | MLIRGenStatements.cpp |
| 20875 | error | the value's [Symbol.…asyncIterator…iterator…]() returns nothing: it gives no iterator to loop over | MLIRGenStatements.cpp |
| 20876 | error | a value spread into a call must be an array, a tuple or an iterable: this one has a length but no elements to read | MLIRGenAccessCall.cpp |
| 20877 | error | the object's accessors of '…' are not of the type of the field of interface '…', … | MLIRTypeHelper.h |
| 20878 | error | the object's accessors of '…' are not known here: a field of interface '…' can be filled by the accessors of an object literal of this module only | MLIRGenInterfaces.cpp |
| 20879 | error | bind with arguments to give the function is not supported: write an arrow …that calls it with them | MLIRGenExpressions.cpp |
| 20880 | error | '…' holds its keys through the garbage collector's weak links, which -mm=… does not have; it needs -mm=gc (a Map …keyed by the objects keeps them alive instead) | MLIRGenExpressions.cpp |
| 20881 | error | element … of a tuple ending in a rest element is read by a rest element ('const [..., ...r] = t') | MLIRGenAccessCall.cpp, MLIRGenVariables.cpp |
| 20882 | error | -mm=own: '…' with no initial value starts from an element of '…', which the array owns and does not give up; give an initial value the accumulator owns ('…(f, init)') | MLIRGenExpressions.cpp |
| 20883 | error | -mm=own: 'JSON.stringify' of a value of type '…' is not supported: it would read an 'any' by its keys, which -mm=own does not | MLIRGenExpressions.cpp |
| 20884 | error | -mm=own: this '…' callback returns its accumulator '…', a borrow of what '…' gave it, which -mm=own cannot give back; return a new accumulator ('{ ...acc, k: v }', '[...acc, x]'), or write the loop with 'for...of' | MLIRGenExpressions.cpp |
| 20885 | error | -mm=own: this 'map' callback returns its element '…', which the array owns and the new array would own too; return a copy ('[...…]', '{ ...… }'), or hold 'Shared<T>' elements | MLIRGenExpressions.cpp |
| 20886 | error | can't read the field '…' of '…' to spread it | MLIRGenImpl.h, MLIRGenVariables.cpp |
| 20887 | error | decorator functions are not supported: '…' would never be called. Call it, or wrap the method in it, where the class is used | MLIRGenClasses.cpp |
| 20888 | error | a function value of type '…' can't be stored as a method: write a method that calls it where the object is made, or declare the member as a function field ('name: (...) => ...') | MLIRGenImpl.h |
| 20889 | warning | a method of another object reads its 'this' as that object is laid out: '…' has other members, or in another order | MLIRGenImpl.h |
| 20890 | error | can't find the 'using' variable '…' | MLIRGenImpl.h |
| 20891 | error | class '…' extends a class that reads locals of the function it is declared in, which a class of the module can't hold: write it as `const … = class extends ...` | MLIRGenClasses.cpp |
| 20892 | error | class '…' reads locals of the function it is declared in, which are not known here: it is used before its declaration, or in a static member of its own | MLIRGenClasses.cpp |
| 20893 | error | class '…' reads locals of the function it is declared in, which a value of '…' can't hold: leave the type out, or give a function that makes one, `() => new …()` | MLIRGenClasses.cpp |
| 20894 | error | a member of class '…' reads '…', a local of the function the class is declared in that is written: under -mm=own the instances hold copies of the function's locals, so only one nothing writes can be read (hold it in a field of an object) | MLIRGenClasses.cpp |
| 20895 | error | this write would be lost: a tuple is a value, and this one is a copy of a tuple that is used elsewhere. Write to the place that holds the tuple, or give this one a tuple of its own ('[...t]') | LostTupleWritePass.cpp |
| 20896 | error | this write would be lost for a copy of the tuple that is used after it: a tuple is a value. Make the copy after the write, or make it a tuple of its own ('[...t]') | LostTupleWritePass.cpp |
| 20897 | warning | the C function is given a copy of the pointer's text, with no room for more: to write through the pointer, declare the variable and the parameter 'Ref<char>' | MLIRGenImpl.h |
| 20898 | warning | C would call this function with its own text, which is no 'string' (it has no length): declare the parameter 'Ref<char>', and make a string of it with '<string>' | MLIRGenImpl.h |
| 20899 | warning | the C function may put its own text in this variable, which is no 'string' (it has no length): declare the variable 'Ref<char>' and the parameter 'Ref<Ref<char>>' | MLIRGenImpl.h |
| 20900 | error | the function can end without a 'return', which gives undefined, and its type '…' does not include undefined: add a 'return' or a 'throw' at its end, or '\| undefined' to the type | MLIRGenFunctions.cpp |
| 20901 | error | '…' is marked @gpu and @npu, so a call does not say which runs it: mark it @kernel, and call gpuLaunch or npuLaunch | MLIRGenExpressions.cpp |
| 20904 | error | a '…' can't be stored in …: its type came from a whole number. Declare it 'number' (e.g. `let s: number = 0`), or store a whole number | MLIRGenImpl.h |
| 20905 | warning | a '…' is given for the parameter '…', an integer, so any fraction is dropped. Declare it 'number' (e.g. `…: number`) to keep it, or give a whole number | MLIRGenExpressions.cpp |
| 20906 | error | an object literal can have only the fields of its type, and '…' is not a field of '…' | MLIRGenExpressions.cpp |
| 20907 | error | an object with the fields of more than one type of '…' can't be given to it: it is kept as one of them, '…', which has no '…'. Add a type with all of its fields to the union | MLIRGenCast.cpp |
| 20908 | error | '…' is still being declared: it can't be joined with an interface by '&' here | MLIRGenTypes.cpp |
| 20909 | error | '…' of '…' can't be called as the method it overrides: … of type '…' can't be given as '…'. Declare the types of the method it overrides | MLIRGenClasses.cpp |
| 20910 | error | an 'object' can't be read as the interface '…' under -mm=own: what it was made as is not known there. Read it as an object type (`as { a: string }`), or declare it as the interface | MLIRGenCast.cpp |
