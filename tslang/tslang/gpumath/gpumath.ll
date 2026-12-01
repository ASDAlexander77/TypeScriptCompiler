; ModuleID = 'I:/TypeScriptCompiler/.claude/worktrees/gpu-nvvm/tslang/tslang/gpumath/.generate/gpumath.bc'
source_filename = "llvm-link"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@ln2HI = internal unnamed_addr constant [2 x double] [double f0x3FE62E42FEE00000, double f0xBFE62E42FEE00000], align 16
@ln2LO = internal unnamed_addr constant [2 x double] [double f0x3DEA39EF35793C76, double f0xBDEA39EF35793C76], align 16
@halF = internal unnamed_addr constant [2 x double] [double 5.000000e-01, double -5.000000e-01], align 16
@bp = internal unnamed_addr constant [2 x double] [double 1.000000e+00, double 1.500000e+00], align 16
@dp_l = internal unnamed_addr constant [2 x double] [double 0.000000e+00, double f0x3E4CFDEB43CFD006], align 16
@dp_h = internal unnamed_addr constant [2 x double] [double 0.000000e+00, double f0x3FE2B80340000000], align 16
@npio2_hw = internal unnamed_addr constant [32 x i32] [i32 1073291771, i32 1074340347, i32 1074977148, i32 1075388923, i32 1075800698, i32 1076025724, i32 1076231611, i32 1076437499, i32 1076643386, i32 1076849274, i32 1076971356, i32 1077074300, i32 1077177244, i32 1077280187, i32 1077383131, i32 1077486075, i32 1077589019, i32 1077691962, i32 1077794906, i32 1077897850, i32 1077968460, i32 1078019932, i32 1078071404, i32 1078122876, i32 1078174348, i32 1078225820, i32 1078277292, i32 1078328763, i32 1078380235, i32 1078431707, i32 1078483179, i32 1078534651], align 16
@two_over_pi = internal constant [66 x i32] [i32 10680707, i32 7228996, i32 1387004, i32 2578385, i32 16069853, i32 12639074, i32 9804092, i32 4427841, i32 16666979, i32 11263675, i32 12935607, i32 2387514, i32 4345298, i32 14681673, i32 3074569, i32 13734428, i32 16653803, i32 1880361, i32 10960616, i32 8533493, i32 3062596, i32 8710556, i32 7349940, i32 6258241, i32 3772886, i32 3769171, i32 3798172, i32 8675211, i32 12450088, i32 3874808, i32 9961438, i32 366607, i32 15675153, i32 9132554, i32 7151469, i32 3571407, i32 2607881, i32 12013382, i32 4155038, i32 6285869, i32 7677882, i32 13102053, i32 15825725, i32 473591, i32 9065106, i32 15363067, i32 6271263, i32 9264392, i32 5636912, i32 4652155, i32 7056368, i32 13614112, i32 10155062, i32 1944035, i32 9527646, i32 15080200, i32 6658437, i32 6231200, i32 6832269, i32 16767104, i32 5075751, i32 3212806, i32 1398474, i32 7579849, i32 6349435, i32 12618859], align 16
@ln2HI.7 = internal unnamed_addr constant [2 x float] [float f0x3F317180, float f0xBF317180], align 4
@ln2LO.8 = internal unnamed_addr constant [2 x float] [float f0x3717F7D1, float f0xB717F7D1], align 4
@halF.9 = internal unnamed_addr constant [2 x float] [float 5.000000e-01, float -5.000000e-01], align 4
@bp.12 = internal unnamed_addr constant [2 x float] [float 1.000000e+00, float 1.500000e+00], align 4
@dp_l.13 = internal unnamed_addr constant [2 x float] [float 0.000000e+00, float f0x35D1CFDC], align 4
@dp_h.14 = internal unnamed_addr constant [2 x float] [float 0.000000e+00, float f0x3F15C000], align 4
@npio2_hw.15 = internal unnamed_addr constant [32 x i32] [i32 1070141184, i32 1078529792, i32 1083624192, i32 1086918400, i32 1090212608, i32 1092012800, i32 1093659904, i32 1095307008, i32 1096954112, i32 1098601216, i32 1099577856, i32 1100401408, i32 1101224960, i32 1102048512, i32 1102872064, i32 1103695616, i32 1104519168, i32 1105342720, i32 1106166272, i32 1106989824, i32 1107554816, i32 1107966464, i32 1108378368, i32 1108790016, i32 1109201920, i32 1109613568, i32 1110025472, i32 1110437120, i32 1110849024, i32 1111260672, i32 1111672576, i32 1112084224], align 16
@two_over_pi.16 = internal constant [198 x i32] [i32 162, i32 249, i32 131, i32 110, i32 78, i32 68, i32 21, i32 41, i32 252, i32 39, i32 87, i32 209, i32 245, i32 52, i32 221, i32 192, i32 219, i32 98, i32 149, i32 153, i32 60, i32 67, i32 144, i32 65, i32 254, i32 81, i32 99, i32 171, i32 222, i32 187, i32 197, i32 97, i32 183, i32 36, i32 110, i32 58, i32 66, i32 77, i32 210, i32 224, i32 6, i32 73, i32 46, i32 234, i32 9, i32 209, i32 146, i32 28, i32 254, i32 29, i32 235, i32 28, i32 177, i32 41, i32 167, i32 62, i32 232, i32 130, i32 53, i32 245, i32 46, i32 187, i32 68, i32 132, i32 233, i32 156, i32 112, i32 38, i32 180, i32 95, i32 126, i32 65, i32 57, i32 145, i32 214, i32 57, i32 131, i32 83, i32 57, i32 244, i32 156, i32 132, i32 95, i32 139, i32 189, i32 249, i32 40, i32 59, i32 31, i32 248, i32 151, i32 255, i32 222, i32 5, i32 152, i32 15, i32 239, i32 47, i32 17, i32 139, i32 90, i32 10, i32 109, i32 31, i32 109, i32 54, i32 126, i32 207, i32 39, i32 203, i32 9, i32 183, i32 79, i32 70, i32 63, i32 102, i32 158, i32 95, i32 234, i32 45, i32 117, i32 39, i32 186, i32 199, i32 235, i32 229, i32 241, i32 123, i32 61, i32 7, i32 57, i32 247, i32 138, i32 82, i32 146, i32 234, i32 107, i32 251, i32 95, i32 177, i32 31, i32 141, i32 93, i32 8, i32 86, i32 3, i32 48, i32 70, i32 252, i32 123, i32 107, i32 171, i32 240, i32 207, i32 188, i32 32, i32 154, i32 244, i32 54, i32 29, i32 169, i32 227, i32 145, i32 97, i32 94, i32 230, i32 27, i32 8, i32 101, i32 153, i32 133, i32 95, i32 20, i32 160, i32 104, i32 64, i32 141, i32 255, i32 216, i32 128, i32 77, i32 115, i32 39, i32 49, i32 6, i32 6, i32 21, i32 86, i32 202, i32 115, i32 168, i32 201, i32 96, i32 226, i32 123, i32 192, i32 140, i32 107], align 16
@init_jk = internal unnamed_addr constant [4 x i32] [i32 2, i32 3, i32 4, i32 6], align 16
@PIo2 = internal unnamed_addr constant [8 x double] [double f0x3FF921FB40000000, double f0x3E74442D00000000, double f0x3CF8469880000000, double f0x3B78CC5160000000, double f0x39F01B8380000000, double f0x387A252040000000, double f0x36E3822280000000, double f0x3569F31D00000000], align 16
@init_jk.21 = internal unnamed_addr constant [3 x i32] [i32 4, i32 7, i32 9], align 4
@PIo2.22 = internal unnamed_addr constant [11 x float] [float f0x3FC90000, float f0x39F00000, float f0x37DA0000, float f0x33A20000, float f0x2E840000, float f0x2B500000, float f0x27C20000, float f0x22D00000, float f0x1FC40000, float f0x1BC60000, float f0x17440000], align 16
@atanhi = internal unnamed_addr constant [4 x double] [double f0x3FDDAC670561BB4F, double f0x3FE921FB54442D18, double f0x3FEF730BD281F69B, double f0x3FF921FB54442D18], align 16
@atanlo = internal unnamed_addr constant [4 x double] [double f0x3C7A2B7F222F65E2, double f0x3C81A62633145C07, double f0x3C7007887AF0CBBD, double f0x3C91A62633145C07], align 16
@one = internal constant double 1.000000e+00, align 8
@two = internal constant double 2.000000e+00, align 8
@tiny = internal constant double 1.000000e-300, align 8
@atanhi.33 = internal unnamed_addr constant [4 x float] [float f0x3EED6338, float f0x3F490FDA, float f0x3F7B985E, float f0x3FC90FDA], align 16
@atanlo.34 = internal unnamed_addr constant [4 x float] [float f0x31AC3769, float f0x33222168, float f0x33140FB4, float f0x33A22168], align 16
@one.41 = internal constant float 1.000000e+00, align 4
@two.42 = internal constant float 2.000000e+00, align 4
@tiny.43 = internal constant float 1.000000e-30, align 4

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @__ieee754_acos(double noundef %0) local_unnamed_addr #0 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp samesign ugt i32 %5, 1072693247
  br i1 %6, label %7, label %18

7:                                                ; preds = %1
  %8 = trunc i64 %2 to i32
  %9 = add nsw i32 %5, -1072693248
  %10 = or i32 %9, %8
  %11 = icmp eq i32 %10, 0
  br i1 %11, label %12, label %15

12:                                               ; preds = %7
  %13 = icmp sgt i32 %4, 0
  %14 = select i1 %13, double 0.000000e+00, double f0x400921FB54442D18
  br label %114

15:                                               ; preds = %7
  %16 = fsub double %0, %0
  %17 = fdiv double %16, %16
  br label %114

18:                                               ; preds = %1
  %19 = icmp samesign ult i32 %5, 1071644672
  br i1 %19, label %20, label %48

20:                                               ; preds = %18
  %21 = icmp samesign ult i32 %5, 1012924417
  br i1 %21, label %114, label %22

22:                                               ; preds = %20
  %23 = fmul double %0, %0
  %24 = fmul double %23, f0x3F023DE10DFDF709
  %25 = fadd double %24, f0x3F49EFE07501B288
  %26 = fmul double %23, %25
  %27 = fadd double %26, f0xBFA48228B5688F3B
  %28 = fmul double %23, %27
  %29 = fadd double %28, f0x3FC9C1550E884455
  %30 = fmul double %23, %29
  %31 = fadd double %30, f0xBFD4D61203EB6F7D
  %32 = fmul double %23, %31
  %33 = fadd double %32, f0x3FC5555555555555
  %34 = fmul double %23, %33
  %35 = fmul double %23, f0x3FB3B8C5B12E9282
  %36 = fadd double %35, f0xBFE6066C1B8D0159
  %37 = fmul double %23, %36
  %38 = fadd double %37, f0x40002AE59C598AC8
  %39 = fmul double %23, %38
  %40 = fadd double %39, f0xC0033A271C8A2D4B
  %41 = fmul double %23, %40
  %42 = fadd double %41, 1.000000e+00
  %43 = fdiv double %34, %42
  %44 = fmul double %0, %43
  %45 = fsub double f0x3C91A62633145C07, %44
  %46 = fsub double %45, %0
  %47 = fadd double %46, f0x3FF921FB54442D18
  br label %114

48:                                               ; preds = %18
  %49 = icmp slt i64 %2, 0
  br i1 %49, label %50, label %79

50:                                               ; preds = %48
  %51 = fadd double %0, 1.000000e+00
  %52 = fmul double %51, 5.000000e-01
  %53 = fmul double %52, f0x3F023DE10DFDF709
  %54 = fadd double %53, f0x3F49EFE07501B288
  %55 = fmul double %52, %54
  %56 = fadd double %55, f0xBFA48228B5688F3B
  %57 = fmul double %52, %56
  %58 = fadd double %57, f0x3FC9C1550E884455
  %59 = fmul double %52, %58
  %60 = fadd double %59, f0xBFD4D61203EB6F7D
  %61 = fmul double %52, %60
  %62 = fadd double %61, f0x3FC5555555555555
  %63 = fmul double %52, %62
  %64 = fmul double %52, f0x3FB3B8C5B12E9282
  %65 = fadd double %64, f0xBFE6066C1B8D0159
  %66 = fmul double %52, %65
  %67 = fadd double %66, f0x40002AE59C598AC8
  %68 = fmul double %52, %67
  %69 = fadd double %68, f0xC0033A271C8A2D4B
  %70 = fmul double %52, %69
  %71 = fadd double %70, 1.000000e+00
  %72 = tail call double @llvm.sqrt.f64(double %52)
  %73 = fdiv double %63, %71
  %74 = fmul double %72, %73
  %75 = fadd double %74, f0xBC91A62633145C07
  %76 = fadd double %72, %75
  %77 = fmul double %76, 2.000000e+00
  %78 = fsub double f0x400921FB54442D18, %77
  br label %114

79:                                               ; preds = %48
  %80 = fsub double 1.000000e+00, %0
  %81 = fmul double %80, 5.000000e-01
  %82 = tail call double @llvm.sqrt.f64(double %81)
  %83 = bitcast double %82 to i64
  %84 = and i64 %83, -4294967296
  %85 = bitcast i64 %84 to double
  %86 = fmul double %85, %85
  %87 = fsub double %81, %86
  %88 = fadd double %82, %85
  %89 = fdiv double %87, %88
  %90 = fmul double %81, f0x3F023DE10DFDF709
  %91 = fadd double %90, f0x3F49EFE07501B288
  %92 = fmul double %81, %91
  %93 = fadd double %92, f0xBFA48228B5688F3B
  %94 = fmul double %81, %93
  %95 = fadd double %94, f0x3FC9C1550E884455
  %96 = fmul double %81, %95
  %97 = fadd double %96, f0xBFD4D61203EB6F7D
  %98 = fmul double %81, %97
  %99 = fadd double %98, f0x3FC5555555555555
  %100 = fmul double %81, %99
  %101 = fmul double %81, f0x3FB3B8C5B12E9282
  %102 = fadd double %101, f0xBFE6066C1B8D0159
  %103 = fmul double %81, %102
  %104 = fadd double %103, f0x40002AE59C598AC8
  %105 = fmul double %81, %104
  %106 = fadd double %105, f0xC0033A271C8A2D4B
  %107 = fmul double %81, %106
  %108 = fadd double %107, 1.000000e+00
  %109 = fdiv double %100, %108
  %110 = fmul double %82, %109
  %111 = fadd double %89, %110
  %112 = fadd double %111, %85
  %113 = fmul double %112, 2.000000e+00
  br label %114

114:                                              ; preds = %20, %15, %12, %79, %50, %22
  %115 = phi double [ %113, %79 ], [ %17, %15 ], [ %47, %22 ], [ %78, %50 ], [ %14, %12 ], [ f0x3FF921FB54442D18, %20 ]
  ret double %115
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.sqrt.f64(double) #1

; Function Attrs: nounwind
define dso_local double @__ieee754_acosh(double noundef %0) local_unnamed_addr #2 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = trunc i64 %2 to i32
  %6 = icmp slt i32 %4, 1072693248
  br i1 %6, label %7, label %10

7:                                                ; preds = %1
  %8 = fsub double %0, %0
  %9 = fdiv double %8, %8
  br label %42

10:                                               ; preds = %1
  %11 = icmp ugt i64 %2, 4733283208366391295
  br i1 %11, label %12, label %19

12:                                               ; preds = %10
  %13 = icmp ugt i64 %2, 9218868437227405311
  br i1 %13, label %14, label %16

14:                                               ; preds = %12
  %15 = fadd double %0, %0
  br label %42

16:                                               ; preds = %12
  %17 = tail call double @__ieee754_log(double noundef %0) #5
  %18 = fadd double %17, f0x3FE62E42FEFA39EF
  br label %42

19:                                               ; preds = %10
  %20 = add nsw i32 %4, -1072693248
  %21 = or i32 %20, %5
  %22 = icmp eq i32 %21, 0
  br i1 %22, label %42, label %23

23:                                               ; preds = %19
  %24 = icmp samesign ugt i64 %2, 4611686022722355199
  br i1 %24, label %25, label %34

25:                                               ; preds = %23
  %26 = fmul double %0, %0
  %27 = fmul double %0, 2.000000e+00
  %28 = fadd double %26, -1.000000e+00
  %29 = tail call double @llvm.sqrt.f64(double %28)
  %30 = fadd double %0, %29
  %31 = fdiv double 1.000000e+00, %30
  %32 = fsub double %27, %31
  %33 = tail call double @__ieee754_log(double noundef %32) #5
  br label %42

34:                                               ; preds = %23
  %35 = fadd double %0, -1.000000e+00
  %36 = fmul double %35, 2.000000e+00
  %37 = fmul double %35, %35
  %38 = fadd double %36, %37
  %39 = tail call double @llvm.sqrt.f64(double %38)
  %40 = fadd double %35, %39
  %41 = tail call double @log1p(double noundef %40) #5
  br label %42

42:                                               ; preds = %19, %34, %25, %16, %14, %7
  %43 = phi double [ %9, %7 ], [ %15, %14 ], [ %18, %16 ], [ %41, %34 ], [ %33, %25 ], [ 0.000000e+00, %19 ]
  ret double %43
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @__ieee754_asin(double noundef %0) local_unnamed_addr #0 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp samesign ugt i32 %5, 1072693247
  br i1 %6, label %7, label %19

7:                                                ; preds = %1
  %8 = trunc i64 %2 to i32
  %9 = add nsw i32 %5, -1072693248
  %10 = or i32 %9, %8
  %11 = icmp eq i32 %10, 0
  br i1 %11, label %12, label %16

12:                                               ; preds = %7
  %13 = fmul double %0, f0x3FF921FB54442D18
  %14 = fmul double %0, f0x3C91A62633145C07
  %15 = fadd double %13, %14
  br label %105

16:                                               ; preds = %7
  %17 = fsub double %0, %0
  %18 = fdiv double %17, %17
  br label %105

19:                                               ; preds = %1
  %20 = icmp samesign ult i32 %5, 1071644672
  br i1 %20, label %21, label %50

21:                                               ; preds = %19
  %22 = icmp samesign ult i32 %5, 1044381696
  br i1 %22, label %23, label %26

23:                                               ; preds = %21
  %24 = fadd double %0, 1.000000e+300
  %25 = fcmp ogt double %24, 1.000000e+00
  br i1 %25, label %105, label %50

26:                                               ; preds = %21
  %27 = fmul double %0, %0
  %28 = fmul double %27, f0x3F023DE10DFDF709
  %29 = fadd double %28, f0x3F49EFE07501B288
  %30 = fmul double %27, %29
  %31 = fadd double %30, f0xBFA48228B5688F3B
  %32 = fmul double %27, %31
  %33 = fadd double %32, f0x3FC9C1550E884455
  %34 = fmul double %27, %33
  %35 = fadd double %34, f0xBFD4D61203EB6F7D
  %36 = fmul double %27, %35
  %37 = fadd double %36, f0x3FC5555555555555
  %38 = fmul double %27, %37
  %39 = fmul double %27, f0x3FB3B8C5B12E9282
  %40 = fadd double %39, f0xBFE6066C1B8D0159
  %41 = fmul double %27, %40
  %42 = fadd double %41, f0x40002AE59C598AC8
  %43 = fmul double %27, %42
  %44 = fadd double %43, f0xC0033A271C8A2D4B
  %45 = fmul double %27, %44
  %46 = fadd double %45, 1.000000e+00
  %47 = fdiv double %38, %46
  %48 = fmul double %0, %47
  %49 = fadd double %0, %48
  br label %105

50:                                               ; preds = %19, %23
  %51 = tail call double @llvm.fabs.f64(double %0)
  %52 = fsub double 1.000000e+00, %51
  %53 = fmul double %52, 5.000000e-01
  %54 = fmul double %53, f0x3F023DE10DFDF709
  %55 = fadd double %54, f0x3F49EFE07501B288
  %56 = fmul double %53, %55
  %57 = fadd double %56, f0xBFA48228B5688F3B
  %58 = fmul double %53, %57
  %59 = fadd double %58, f0x3FC9C1550E884455
  %60 = fmul double %53, %59
  %61 = fadd double %60, f0xBFD4D61203EB6F7D
  %62 = fmul double %53, %61
  %63 = fadd double %62, f0x3FC5555555555555
  %64 = fmul double %53, %63
  %65 = fmul double %53, f0x3FB3B8C5B12E9282
  %66 = fadd double %65, f0xBFE6066C1B8D0159
  %67 = fmul double %53, %66
  %68 = fadd double %67, f0x40002AE59C598AC8
  %69 = fmul double %53, %68
  %70 = fadd double %69, f0xC0033A271C8A2D4B
  %71 = fmul double %53, %70
  %72 = fadd double %71, 1.000000e+00
  %73 = tail call double @llvm.sqrt.f64(double %53)
  %74 = icmp samesign ugt i32 %5, 1072640818
  br i1 %74, label %75, label %82

75:                                               ; preds = %50
  %76 = fdiv double %64, %72
  %77 = fmul double %73, %76
  %78 = fadd double %73, %77
  %79 = fmul double %78, 2.000000e+00
  %80 = fadd double %79, f0xBC91A62633145C07
  %81 = fsub double f0x3FF921FB54442D18, %80
  br label %100

82:                                               ; preds = %50
  %83 = bitcast double %73 to i64
  %84 = and i64 %83, -4294967296
  %85 = bitcast i64 %84 to double
  %86 = fmul double %85, %85
  %87 = fsub double %53, %86
  %88 = fadd double %73, %85
  %89 = fdiv double %87, %88
  %90 = fdiv double %64, %72
  %91 = fmul double %73, 2.000000e+00
  %92 = fmul double %91, %90
  %93 = fmul double %89, 2.000000e+00
  %94 = fsub double f0x3C91A62633145C07, %93
  %95 = fmul double %85, 2.000000e+00
  %96 = fsub double f0x3FE921FB54442D18, %95
  %97 = fsub double %94, %92
  %98 = fadd double %96, %97
  %99 = fadd double %98, f0x3FE921FB54442D18
  br label %100

100:                                              ; preds = %82, %75
  %101 = phi double [ %81, %75 ], [ %99, %82 ]
  %102 = icmp sgt i32 %4, 0
  br i1 %102, label %105, label %103

103:                                              ; preds = %100
  %104 = fneg double %101
  br label %105

105:                                              ; preds = %100, %23, %12, %16, %103, %26
  %106 = phi double [ %49, %26 ], [ %18, %16 ], [ %0, %23 ], [ %104, %103 ], [ %15, %12 ], [ %101, %100 ]
  ret double %106
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fabs.f64(double) #1

; Function Attrs: nounwind
define dso_local double @__ieee754_atan2(double noundef %0, double noundef %1) local_unnamed_addr #2 {
  %3 = bitcast double %1 to i64
  %4 = lshr i64 %3, 32
  %5 = trunc nuw i64 %4 to i32
  %6 = trunc i64 %3 to i32
  %7 = and i32 %5, 2147483647
  %8 = bitcast double %0 to i64
  %9 = lshr i64 %8, 32
  %10 = trunc nuw i64 %9 to i32
  %11 = trunc i64 %8 to i32
  %12 = and i32 %10, 2147483647
  %13 = icmp ne i32 %6, 0
  %14 = zext i1 %13 to i32
  %15 = or i32 %7, %14
  %16 = icmp samesign ugt i32 %15, 2146435072
  br i1 %16, label %22, label %17

17:                                               ; preds = %2
  %18 = icmp ne i32 %11, 0
  %19 = zext i1 %18 to i32
  %20 = or i32 %12, %19
  %21 = icmp samesign ugt i32 %20, 2146435072
  br i1 %21, label %22, label %24

22:                                               ; preds = %17, %2
  %23 = fadd double %0, %1
  br label %81

24:                                               ; preds = %17
  %25 = add nsw i32 %5, -1072693248
  %26 = or i32 %25, %6
  %27 = icmp eq i32 %26, 0
  br i1 %27, label %28, label %30

28:                                               ; preds = %24
  %29 = tail call double @atan(double noundef %0) #5
  br label %81

30:                                               ; preds = %24
  %31 = lshr i32 %10, 31
  %32 = lshr i32 %5, 30
  %33 = and i32 %32, 2
  %34 = or disjoint i32 %33, %31
  %35 = or i32 %12, %11
  %36 = icmp eq i32 %35, 0
  br i1 %36, label %37, label %39

37:                                               ; preds = %30
  switch i32 %34, label %38 [
    i32 0, label %81
    i32 1, label %81
    i32 2, label %54
    i32 3, label %55
  ]

38:                                               ; preds = %71, %52, %48, %37
  unreachable

39:                                               ; preds = %30
  %40 = or i32 %7, %6
  %41 = icmp eq i32 %40, 0
  br i1 %41, label %42, label %44

42:                                               ; preds = %39
  %43 = tail call double @llvm.copysign.f64(double f0x3FF921FB54442D18, double %0)
  br label %81

44:                                               ; preds = %39
  %45 = icmp eq i32 %7, 2146435072
  %46 = icmp eq i32 %12, 2146435072
  br i1 %45, label %47, label %56

47:                                               ; preds = %44
  br i1 %46, label %48, label %52

48:                                               ; preds = %47
  switch i32 %34, label %38 [
    i32 0, label %81
    i32 1, label %49
    i32 2, label %50
    i32 3, label %51
  ]

49:                                               ; preds = %48
  br label %81

50:                                               ; preds = %48
  br label %81

51:                                               ; preds = %48
  br label %81

52:                                               ; preds = %47
  switch i32 %34, label %38 [
    i32 0, label %81
    i32 1, label %53
    i32 2, label %54
    i32 3, label %55
  ]

53:                                               ; preds = %52
  br label %81

54:                                               ; preds = %37, %52
  br label %81

55:                                               ; preds = %37, %52
  br label %81

56:                                               ; preds = %44
  br i1 %46, label %57, label %59

57:                                               ; preds = %56
  %58 = tail call double @llvm.copysign.f64(double f0x3FF921FB54442D18, double %0)
  br label %81

59:                                               ; preds = %56
  %60 = sub nsw i32 %12, %7
  %61 = ashr i32 %60, 20
  %62 = icmp sgt i32 %61, 60
  br i1 %62, label %71, label %63

63:                                               ; preds = %59
  %64 = icmp slt i64 %3, 0
  %65 = icmp slt i32 %61, -60
  %66 = and i1 %64, %65
  br i1 %66, label %71, label %67

67:                                               ; preds = %63
  %68 = fdiv double %0, %1
  %69 = tail call double @llvm.fabs.f64(double %68)
  %70 = tail call double @atan(double noundef %69) #5
  br label %71

71:                                               ; preds = %63, %59, %67
  %72 = phi double [ %70, %67 ], [ f0x3FF921FB54442D18, %59 ], [ 0.000000e+00, %63 ]
  switch i32 %34, label %38 [
    i32 0, label %81
    i32 1, label %73
    i32 2, label %75
    i32 3, label %78
  ]

73:                                               ; preds = %71
  %74 = fneg double %72
  br label %81

75:                                               ; preds = %71
  %76 = fadd double %72, f0xBCA1A62633145C07
  %77 = fsub double f0x400921FB54442D18, %76
  br label %81

78:                                               ; preds = %71
  %79 = fadd double %72, f0xBCA1A62633145C07
  %80 = fadd double %79, f0xC00921FB54442D18
  br label %81

81:                                               ; preds = %71, %52, %48, %37, %37, %78, %75, %73, %57, %55, %54, %53, %51, %50, %49, %42, %28, %22
  %82 = phi double [ %23, %22 ], [ %29, %28 ], [ %43, %42 ], [ %58, %57 ], [ %80, %78 ], [ 0.000000e+00, %52 ], [ %74, %73 ], [ %77, %75 ], [ %0, %37 ], [ f0xBFE921FB54442D18, %49 ], [ f0x4002D97C7F3321D2, %50 ], [ f0xC002D97C7F3321D2, %51 ], [ f0x3FE921FB54442D18, %48 ], [ -0.000000e+00, %53 ], [ f0x400921FB54442D18, %54 ], [ f0xC00921FB54442D18, %55 ], [ %0, %37 ], [ %72, %71 ]
  ret double %82
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.copysign.f64(double, double) #1

; Function Attrs: nounwind
define dso_local double @__ieee754_atanh(double noundef %0) local_unnamed_addr #2 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = and i64 %2, 4294967295
  %7 = icmp ne i64 %6, 0
  %8 = zext i1 %7 to i32
  %9 = or i32 %5, %8
  %10 = icmp samesign ugt i32 %9, 1072693248
  br i1 %10, label %11, label %14

11:                                               ; preds = %1
  %12 = fsub double %0, %0
  %13 = fdiv double %12, %12
  br label %42

14:                                               ; preds = %1
  %15 = icmp eq i32 %5, 1072693248
  br i1 %15, label %16, label %18

16:                                               ; preds = %14
  %17 = fdiv double %0, 0.000000e+00
  br label %42

18:                                               ; preds = %14
  %19 = icmp samesign ult i32 %5, 1043333120
  %20 = fadd double %0, 1.000000e+300
  %21 = fcmp ogt double %20, 0.000000e+00
  %22 = and i1 %21, %19
  br i1 %22, label %42, label %23

23:                                               ; preds = %18
  %24 = tail call double @llvm.fabs.f64(double %0)
  %25 = icmp samesign ult i32 %5, 1071644672
  %26 = fadd double %24, %24
  br i1 %25, label %27, label %32

27:                                               ; preds = %23
  %28 = fmul double %24, %26
  %29 = fsub double 1.000000e+00, %24
  %30 = fdiv double %28, %29
  %31 = fadd double %26, %30
  br label %35

32:                                               ; preds = %23
  %33 = fsub double 1.000000e+00, %24
  %34 = fdiv double %26, %33
  br label %35

35:                                               ; preds = %32, %27
  %36 = phi double [ %34, %32 ], [ %31, %27 ]
  %37 = tail call double @log1p(double noundef %36) #5
  %38 = fmul double %37, 5.000000e-01
  %39 = icmp sgt i64 %2, -1
  br i1 %39, label %42, label %40

40:                                               ; preds = %35
  %41 = fneg double %38
  br label %42

42:                                               ; preds = %35, %18, %40, %16, %11
  %43 = phi double [ %13, %11 ], [ %17, %16 ], [ %41, %40 ], [ %0, %18 ], [ %38, %35 ]
  ret double %43
}

; Function Attrs: nounwind
define dso_local double @__ieee754_cosh(double noundef %0) local_unnamed_addr #2 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp samesign ugt i32 %5, 2146435071
  br i1 %6, label %7, label %9

7:                                                ; preds = %1
  %8 = fmul double %0, %0
  br label %48

9:                                                ; preds = %1
  %10 = icmp samesign ult i32 %5, 1071001155
  br i1 %10, label %11, label %21

11:                                               ; preds = %9
  %12 = tail call double @llvm.fabs.f64(double %0)
  %13 = tail call double @expm1(double noundef %12) #5
  %14 = fadd double %13, 1.000000e+00
  %15 = icmp samesign ult i32 %5, 1015021568
  br i1 %15, label %48, label %16

16:                                               ; preds = %11
  %17 = fmul double %13, %13
  %18 = fadd double %14, %14
  %19 = fdiv double %17, %18
  %20 = fadd double %19, 1.000000e+00
  br label %48

21:                                               ; preds = %9
  %22 = icmp samesign ult i32 %5, 1077280768
  br i1 %22, label %23, label %29

23:                                               ; preds = %21
  %24 = tail call double @llvm.fabs.f64(double %0)
  %25 = tail call double @__ieee754_exp(double noundef %24) #5
  %26 = fmul double %25, 5.000000e-01
  %27 = fdiv double 5.000000e-01, %25
  %28 = fadd double %26, %27
  br label %48

29:                                               ; preds = %21
  %30 = icmp samesign ult i32 %5, 1082535490
  br i1 %30, label %31, label %35

31:                                               ; preds = %29
  %32 = tail call double @llvm.fabs.f64(double %0)
  %33 = tail call double @__ieee754_exp(double noundef %32) #5
  %34 = fmul double %33, 5.000000e-01
  br label %48

35:                                               ; preds = %29
  %36 = icmp samesign ult i32 %5, 1082536910
  br i1 %36, label %42, label %37

37:                                               ; preds = %35
  %38 = trunc i64 %2 to i32
  %39 = icmp eq i32 %5, 1082536910
  %40 = icmp ult i32 %38, -1883637634
  %41 = and i1 %40, %39
  br i1 %41, label %42, label %48

42:                                               ; preds = %37, %35
  %43 = tail call double @llvm.fabs.f64(double %0)
  %44 = fmul double %43, 5.000000e-01
  %45 = tail call double @__ieee754_exp(double noundef %44) #5
  %46 = fmul double %45, 5.000000e-01
  %47 = fmul double %45, %46
  br label %48

48:                                               ; preds = %37, %11, %42, %31, %23, %16, %7
  %49 = phi double [ %8, %7 ], [ %14, %11 ], [ %20, %16 ], [ %28, %23 ], [ %34, %31 ], [ %47, %42 ], [ +inf, %37 ]
  ret double %49
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @__ieee754_exp(double noundef %0) local_unnamed_addr #0 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = lshr i32 %4, 31
  %6 = and i32 %4, 2147483647
  %7 = icmp samesign ugt i32 %6, 1082535489
  br i1 %7, label %8, label %24

8:                                                ; preds = %1
  %9 = icmp samesign ugt i32 %6, 2146435071
  br i1 %9, label %10, label %20

10:                                               ; preds = %8
  %11 = trunc i64 %2 to i32
  %12 = and i32 %4, 1048575
  %13 = or i32 %12, %11
  %14 = icmp eq i32 %13, 0
  br i1 %14, label %17, label %15

15:                                               ; preds = %10
  %16 = fadd double %0, %0
  br label %109

17:                                               ; preds = %10
  %18 = icmp sgt i64 %2, -1
  %19 = select i1 %18, double %0, double 0.000000e+00
  br label %109

20:                                               ; preds = %8
  %21 = fcmp ogt double %0, f0x40862E42FEFA39EF
  br i1 %21, label %109, label %22

22:                                               ; preds = %20
  %23 = fcmp olt double %0, f0xC0874910D52D3051
  br i1 %23, label %109, label %36

24:                                               ; preds = %1
  %25 = icmp samesign ugt i32 %6, 1071001154
  br i1 %25, label %26, label %52

26:                                               ; preds = %24
  %27 = icmp samesign ult i32 %6, 1072734898
  br i1 %27, label %28, label %36

28:                                               ; preds = %26
  %29 = zext nneg i32 %5 to i64
  %30 = getelementptr inbounds nuw [8 x i8], ptr @ln2HI, i64 %29
  %31 = load double, ptr %30, align 8, !tbaa !7
  %32 = getelementptr inbounds nuw [8 x i8], ptr @ln2LO, i64 %29
  %33 = load double, ptr %32, align 8, !tbaa !7
  %34 = xor i32 %5, 1
  %35 = sub nsw i32 %34, %5
  br label %46

36:                                               ; preds = %22, %26
  %37 = fmul double %0, f0x3FF71547652B82FE
  %38 = zext nneg i32 %5 to i64
  %39 = getelementptr inbounds nuw [8 x i8], ptr @halF, i64 %38
  %40 = load double, ptr %39, align 8, !tbaa !7
  %41 = fadd double %37, %40
  %42 = fptosi double %41 to i32
  %43 = sitofp i32 %42 to double
  %44 = fmul nnan double %43, f0x3FE62E42FEE00000
  %45 = fmul nnan double %43, f0x3DEA39EF35793C76
  br label %46

46:                                               ; preds = %36, %28
  %47 = phi i32 [ %35, %28 ], [ %42, %36 ]
  %48 = phi double [ %33, %28 ], [ %45, %36 ]
  %49 = phi double [ %31, %28 ], [ %44, %36 ]
  %50 = fsub double %0, %49
  %51 = fsub double %50, %48
  br label %59

52:                                               ; preds = %24
  %53 = icmp samesign ult i32 %6, 1039138816
  %54 = fadd double %0, 1.000000e+300
  %55 = fcmp ogt double %54, 1.000000e+00
  %56 = and i1 %55, %53
  br i1 %56, label %57, label %59

57:                                               ; preds = %52
  %58 = fadd double %0, 1.000000e+00
  br label %109

59:                                               ; preds = %52, %46
  %60 = phi i32 [ %47, %46 ], [ 0, %52 ]
  %61 = phi double [ %48, %46 ], [ undef, %52 ]
  %62 = phi double [ %50, %46 ], [ undef, %52 ]
  %63 = phi double [ %51, %46 ], [ %0, %52 ]
  %64 = fmul double %63, %63
  %65 = fmul double %64, f0x3E66376972BEA4D0
  %66 = fadd double %65, f0xBEBBBD41C5D26BF1
  %67 = fmul double %64, %66
  %68 = fadd double %67, f0x3F11566AAF25DE2C
  %69 = fmul double %64, %68
  %70 = fadd double %69, f0xBF66C16C16BEBD93
  %71 = fmul double %64, %70
  %72 = fadd double %71, f0x3FC555555555553E
  %73 = fmul double %64, %72
  %74 = fsub double %63, %73
  %75 = icmp eq i32 %60, 0
  %76 = fmul double %63, %74
  br i1 %75, label %77, label %82

77:                                               ; preds = %59
  %78 = fadd double %74, -2.000000e+00
  %79 = fdiv double %76, %78
  %80 = fsub double %63, %79
  %81 = fadd double %80, 1.000000e+00
  br label %109

82:                                               ; preds = %59
  %83 = fsub double 2.000000e+00, %74
  %84 = fdiv double %76, %83
  %85 = fsub double %61, %84
  %86 = fsub double %62, %85
  %87 = fadd double %86, 1.000000e+00
  %88 = icmp sgt i32 %60, -1022
  %89 = bitcast double %87 to i64
  %90 = lshr i64 %89, 32
  %91 = trunc nuw i64 %90 to i32
  %92 = shl i32 %60, 20
  br i1 %88, label %93, label %100

93:                                               ; preds = %82
  %94 = add i32 %92, %91
  %95 = zext i32 %94 to i64
  %96 = shl nuw i64 %95, 32
  %97 = and i64 %89, 4294967295
  %98 = or disjoint i64 %96, %97
  %99 = bitcast i64 %98 to double
  br label %109

100:                                              ; preds = %82
  %101 = add i32 %92, 1048576000
  %102 = add i32 %101, %91
  %103 = zext i32 %102 to i64
  %104 = shl nuw i64 %103, 32
  %105 = and i64 %89, 4294967295
  %106 = or disjoint i64 %104, %105
  %107 = bitcast i64 %106 to double
  %108 = fmul double %107, f0x0170000000000000
  br label %109

109:                                              ; preds = %22, %20, %15, %17, %100, %93, %77, %57
  %110 = phi double [ %58, %57 ], [ %19, %17 ], [ +inf, %20 ], [ %81, %77 ], [ %99, %93 ], [ %108, %100 ], [ %16, %15 ], [ 0.000000e+00, %22 ]
  ret double %110
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @__ieee754_log(double noundef %0) local_unnamed_addr #0 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = icmp slt i32 %4, 1048576
  br i1 %5, label %6, label %21

6:                                                ; preds = %1
  %7 = trunc i64 %2 to i32
  %8 = and i32 %4, 2147483647
  %9 = or i32 %8, %7
  %10 = icmp eq i32 %9, 0
  br i1 %10, label %128, label %11

11:                                               ; preds = %6
  %12 = icmp slt i64 %2, 0
  br i1 %12, label %13, label %16

13:                                               ; preds = %11
  %14 = fsub double %0, %0
  %15 = fdiv double %14, 0.000000e+00
  br label %128

16:                                               ; preds = %11
  %17 = fmul double %0, f0x4350000000000000
  %18 = bitcast double %17 to i64
  %19 = lshr i64 %18, 32
  %20 = trunc nuw i64 %19 to i32
  br label %21

21:                                               ; preds = %16, %1
  %22 = phi i32 [ %20, %16 ], [ %4, %1 ]
  %23 = phi i32 [ -54, %16 ], [ 0, %1 ]
  %24 = phi double [ %17, %16 ], [ %0, %1 ]
  %25 = icmp sgt i32 %22, 2146435071
  br i1 %25, label %26, label %28

26:                                               ; preds = %21
  %27 = fadd double %24, %24
  br label %128

28:                                               ; preds = %21
  %29 = ashr i32 %22, 20
  %30 = add nsw i32 %29, -1023
  %31 = add nsw i32 %30, %23
  %32 = and i32 %22, 1048575
  %33 = add nuw nsw i32 %32, 614244
  %34 = and i32 %33, 1048576
  %35 = or disjoint i32 %34, %32
  %36 = xor i32 %35, 1072693248
  %37 = bitcast double %24 to i64
  %38 = zext nneg i32 %36 to i64
  %39 = shl nuw nsw i64 %38, 32
  %40 = and i64 %37, 4294967295
  %41 = or disjoint i64 %39, %40
  %42 = bitcast i64 %41 to double
  %43 = lshr i32 %33, 20
  %44 = add nsw i32 %31, %43
  %45 = fadd double %42, -1.000000e+00
  %46 = add nsw i32 %22, 2
  %47 = and i32 %46, 1048575
  %48 = icmp samesign ult i32 %47, 3
  br i1 %48, label %49, label %73

49:                                               ; preds = %28
  %50 = fcmp oeq double %45, 0.000000e+00
  br i1 %50, label %51, label %58

51:                                               ; preds = %49
  %52 = icmp eq i32 %44, 0
  br i1 %52, label %128, label %53

53:                                               ; preds = %51
  %54 = sitofp i32 %44 to double
  %55 = fmul nnan double %54, f0x3FE62E42FEE00000
  %56 = fmul nnan double %54, f0x3DEA39EF35793C76
  %57 = fadd double %55, %56
  br label %128

58:                                               ; preds = %49
  %59 = fmul double %45, %45
  %60 = fmul double %45, f0x3FD5555555555555
  %61 = fsub double 5.000000e-01, %60
  %62 = fmul double %59, %61
  %63 = icmp eq i32 %44, 0
  br i1 %63, label %64, label %66

64:                                               ; preds = %58
  %65 = fsub double %45, %62
  br label %128

66:                                               ; preds = %58
  %67 = sitofp i32 %44 to double
  %68 = fmul nnan double %67, f0x3FE62E42FEE00000
  %69 = fmul nnan double %67, f0x3DEA39EF35793C76
  %70 = fsub double %62, %69
  %71 = fsub double %70, %45
  %72 = fsub double %68, %71
  br label %128

73:                                               ; preds = %28
  %74 = fadd double %45, 2.000000e+00
  %75 = fdiv double %45, %74
  %76 = sitofp i32 %44 to double
  %77 = fmul double %75, %75
  %78 = add nsw i32 %32, -398458
  %79 = fmul double %77, %77
  %80 = sub nsw i32 440401, %32
  %81 = fmul double %79, f0x3FC39A09D078C69F
  %82 = fadd double %81, f0x3FCC71C51D8E78AF
  %83 = fmul double %79, %82
  %84 = fadd double %83, f0x3FD999999997FA04
  %85 = fmul double %79, %84
  %86 = fmul double %79, f0x3FC2F112DF3E5244
  %87 = fadd double %86, f0x3FC7466496CB03DE
  %88 = fmul double %79, %87
  %89 = fadd double %88, f0x3FD2492494229359
  %90 = fmul double %79, %89
  %91 = fadd double %90, f0x3FE5555555555593
  %92 = fmul double %77, %91
  %93 = or i32 %78, %80
  %94 = fadd double %85, %92
  %95 = icmp sgt i32 %93, 0
  br i1 %95, label %96, label %114

96:                                               ; preds = %73
  %97 = fmul double %45, 5.000000e-01
  %98 = fmul double %45, %97
  %99 = icmp eq i32 %44, 0
  br i1 %99, label %100, label %105

100:                                              ; preds = %96
  %101 = fadd double %98, %94
  %102 = fmul double %75, %101
  %103 = fsub double %102, %98
  %104 = fadd double %45, %103
  br label %128

105:                                              ; preds = %96
  %106 = fmul nnan double %76, f0x3FE62E42FEE00000
  %107 = fadd double %98, %94
  %108 = fmul double %75, %107
  %109 = fmul nnan double %76, f0x3DEA39EF35793C76
  %110 = fadd double %109, %108
  %111 = fsub double %98, %110
  %112 = fsub double %111, %45
  %113 = fsub double %106, %112
  br label %128

114:                                              ; preds = %73
  %115 = icmp eq i32 %44, 0
  br i1 %115, label %116, label %120

116:                                              ; preds = %114
  %117 = fsub double %45, %94
  %118 = fmul double %75, %117
  %119 = fsub double %45, %118
  br label %128

120:                                              ; preds = %114
  %121 = fmul nnan double %76, f0x3FE62E42FEE00000
  %122 = fsub double %45, %94
  %123 = fmul double %75, %122
  %124 = fmul nnan double %76, f0x3DEA39EF35793C76
  %125 = fsub double %123, %124
  %126 = fsub double %125, %45
  %127 = fsub double %121, %126
  br label %128

128:                                              ; preds = %51, %6, %120, %116, %105, %100, %66, %64, %53, %26, %13
  %129 = phi double [ %127, %120 ], [ %15, %13 ], [ %27, %26 ], [ -inf, %6 ], [ %57, %53 ], [ %65, %64 ], [ %72, %66 ], [ %104, %100 ], [ %113, %105 ], [ %119, %116 ], [ 0.000000e+00, %51 ]
  ret double %129
}

; Function Attrs: nounwind
define dso_local double @__ieee754_log10(double noundef %0) local_unnamed_addr #2 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = icmp slt i32 %4, 1048576
  br i1 %5, label %6, label %21

6:                                                ; preds = %1
  %7 = trunc i64 %2 to i32
  %8 = and i32 %4, 2147483647
  %9 = or i32 %8, %7
  %10 = icmp eq i32 %9, 0
  br i1 %10, label %51, label %11

11:                                               ; preds = %6
  %12 = icmp slt i64 %2, 0
  br i1 %12, label %13, label %16

13:                                               ; preds = %11
  %14 = fsub double %0, %0
  %15 = fdiv double %14, 0.000000e+00
  br label %51

16:                                               ; preds = %11
  %17 = fmul double %0, f0x4350000000000000
  %18 = bitcast double %17 to i64
  %19 = lshr i64 %18, 32
  %20 = trunc nuw i64 %19 to i32
  br label %21

21:                                               ; preds = %16, %1
  %22 = phi i32 [ %20, %16 ], [ %4, %1 ]
  %23 = phi i32 [ -54, %16 ], [ 0, %1 ]
  %24 = phi double [ %17, %16 ], [ %0, %1 ]
  %25 = icmp sgt i32 %22, 2146435071
  br i1 %25, label %26, label %28

26:                                               ; preds = %21
  %27 = fadd double %24, %24
  br label %51

28:                                               ; preds = %21
  %29 = ashr i32 %22, 20
  %30 = add nsw i32 %29, -1023
  %31 = add nsw i32 %30, %23
  %32 = lshr i32 %31, 31
  %33 = and i32 %22, 1048575
  %34 = shl nuw nsw i32 %32, 20
  %35 = or disjoint i32 %34, %33
  %36 = xor i32 %35, 1072693248
  %37 = add nsw i32 %32, %31
  %38 = sitofp i32 %37 to double
  %39 = bitcast double %24 to i64
  %40 = zext nneg i32 %36 to i64
  %41 = shl nuw nsw i64 %40, 32
  %42 = and i64 %39, 4294967295
  %43 = or disjoint i64 %41, %42
  %44 = bitcast i64 %43 to double
  %45 = fmul nnan double %38, f0x3D59FEF311F12B36
  %46 = tail call double @__ieee754_log(double noundef %44) #5
  %47 = fmul double %46, f0x3FDBCB7B1526E50E
  %48 = fadd double %45, %47
  %49 = fmul nnan double %38, f0x3FD34413509F6000
  %50 = fadd double %49, %48
  br label %51

51:                                               ; preds = %6, %28, %26, %13
  %52 = phi double [ %50, %28 ], [ %15, %13 ], [ %27, %26 ], [ -inf, %6 ]
  ret double %52
}

; Function Attrs: nounwind
define dso_local double @__ieee754_pow(double noundef %0, double noundef %1) local_unnamed_addr #2 {
  %3 = bitcast double %0 to i64
  %4 = lshr i64 %3, 32
  %5 = trunc nuw i64 %4 to i32
  %6 = trunc i64 %3 to i32
  %7 = bitcast double %1 to i64
  %8 = lshr i64 %7, 32
  %9 = trunc nuw i64 %8 to i32
  %10 = trunc i64 %7 to i32
  %11 = and i32 %5, 2147483647
  %12 = and i32 %9, 2147483647
  %13 = or i32 %12, %10
  %14 = icmp eq i32 %13, 0
  br i1 %14, label %15, label %24

15:                                               ; preds = %2
  %16 = and i32 %5, 2146959360
  %17 = icmp ne i32 %16, 2146435072
  %18 = and i32 %5, 524287
  %19 = or i32 %18, %6
  %20 = icmp eq i32 %19, 0
  %21 = select i1 %17, i1 true, i1 %20
  br i1 %21, label %415, label %22

22:                                               ; preds = %15
  %23 = fadd double %0, %1
  br label %415

24:                                               ; preds = %2
  %25 = icmp samesign ugt i32 %11, 2146435072
  br i1 %25, label %36, label %26

26:                                               ; preds = %24
  %27 = icmp eq i32 %11, 2146435072
  %28 = icmp ne i32 %6, 0
  %29 = and i1 %28, %27
  %30 = icmp samesign ugt i32 %12, 2146435072
  %31 = select i1 %29, i1 true, i1 %30
  br i1 %31, label %36, label %32

32:                                               ; preds = %26
  %33 = icmp eq i32 %12, 2146435072
  %34 = icmp ne i32 %10, 0
  %35 = and i1 %34, %33
  br i1 %35, label %36, label %49

36:                                               ; preds = %32, %26, %24
  %37 = add nsw i32 %5, -1072693248
  %38 = or i32 %37, %6
  %39 = icmp eq i32 %38, 0
  br i1 %39, label %40, label %47

40:                                               ; preds = %36
  %41 = and i32 %9, 2146959360
  %42 = icmp ne i32 %41, 2146435072
  %43 = and i32 %9, 524287
  %44 = or i32 %43, %10
  %45 = icmp eq i32 %44, 0
  %46 = or i1 %42, %45
  br i1 %46, label %415, label %47

47:                                               ; preds = %40, %36
  %48 = fadd double %0, %1
  br label %415

49:                                               ; preds = %32
  %50 = icmp slt i64 %3, 0
  br i1 %50, label %51, label %76

51:                                               ; preds = %49
  %52 = icmp samesign ugt i32 %12, 1128267775
  br i1 %52, label %76, label %53

53:                                               ; preds = %51
  %54 = icmp samesign ugt i32 %12, 1072693247
  br i1 %54, label %55, label %76

55:                                               ; preds = %53
  %56 = lshr i32 %12, 20
  %57 = icmp samesign ugt i32 %12, 1094713343
  br i1 %57, label %58, label %66

58:                                               ; preds = %55
  %59 = sub nuw nsw i32 1075, %56
  %60 = lshr i32 %10, %59
  %61 = shl i32 %60, %59
  %62 = icmp eq i32 %61, %10
  br i1 %62, label %63, label %76

63:                                               ; preds = %58
  %64 = and i32 %60, 1
  %65 = sub nuw nsw i32 2, %64
  br label %76

66:                                               ; preds = %55
  %67 = icmp eq i32 %10, 0
  br i1 %67, label %68, label %110

68:                                               ; preds = %66
  %69 = sub nsw i32 1043, %56
  %70 = lshr i32 %12, %69
  %71 = shl i32 %70, %69
  %72 = icmp eq i32 %71, %12
  br i1 %72, label %73, label %93

73:                                               ; preds = %68
  %74 = and i32 %70, 1
  %75 = sub nuw nsw i32 2, %74
  br label %93

76:                                               ; preds = %51, %63, %58, %53, %49
  %77 = phi i32 [ 0, %49 ], [ %65, %63 ], [ 0, %58 ], [ 0, %53 ], [ 2, %51 ]
  %78 = icmp eq i32 %10, 0
  br i1 %78, label %79, label %110

79:                                               ; preds = %76
  br i1 %33, label %80, label %93

80:                                               ; preds = %79
  %81 = add nsw i32 %11, -1072693248
  %82 = or i32 %81, %6
  %83 = icmp eq i32 %82, 0
  br i1 %83, label %415, label %84

84:                                               ; preds = %80
  %85 = icmp samesign ugt i32 %11, 1072693247
  br i1 %85, label %86, label %89

86:                                               ; preds = %84
  %87 = icmp sgt i64 %7, -1
  %88 = select i1 %87, double %1, double 0.000000e+00
  br label %415

89:                                               ; preds = %84
  %90 = icmp slt i64 %7, 0
  %91 = fneg double %1
  %92 = select i1 %90, double %91, double 0.000000e+00
  br label %415

93:                                               ; preds = %68, %73, %79
  %94 = phi i32 [ %77, %79 ], [ 0, %68 ], [ %75, %73 ]
  %95 = icmp eq i32 %12, 1072693248
  br i1 %95, label %96, label %100

96:                                               ; preds = %93
  %97 = icmp slt i64 %7, 0
  br i1 %97, label %98, label %415

98:                                               ; preds = %96
  %99 = fdiv double 1.000000e+00, %0
  br label %415

100:                                              ; preds = %93
  %101 = icmp eq i64 %8, 1073741824
  br i1 %101, label %102, label %104

102:                                              ; preds = %100
  %103 = fmul double %0, %0
  br label %415

104:                                              ; preds = %100
  %105 = icmp eq i64 %8, 1071644672
  %106 = icmp sgt i64 %3, -1
  %107 = and i1 %106, %105
  br i1 %107, label %108, label %110

108:                                              ; preds = %104
  %109 = tail call double @llvm.sqrt.f64(double %0)
  br label %415

110:                                              ; preds = %66, %104, %76
  %111 = phi i32 [ %94, %104 ], [ %77, %76 ], [ 0, %66 ]
  %112 = tail call double @llvm.fabs.f64(double %0)
  %113 = icmp eq i32 %6, 0
  br i1 %113, label %114, label %130

114:                                              ; preds = %110
  switch i32 %5, label %130 [
    i32 -1048576, label %115
    i32 -1074790400, label %115
    i32 -2147483648, label %115
    i32 2146435072, label %115
    i32 1072693248, label %115
    i32 0, label %115
  ]

115:                                              ; preds = %114, %114, %114, %114, %114, %114
  %116 = icmp slt i64 %7, 0
  %117 = fdiv double 1.000000e+00, %112
  %118 = select i1 %116, double %117, double %112
  br i1 %50, label %119, label %415

119:                                              ; preds = %115
  %120 = add nsw i32 %11, -1072693248
  %121 = or i32 %111, %120
  %122 = icmp eq i32 %121, 0
  br i1 %122, label %123, label %126

123:                                              ; preds = %119
  %124 = fsub double %118, %118
  %125 = fdiv double %124, %124
  br label %415

126:                                              ; preds = %119
  %127 = icmp eq i32 %111, 1
  br i1 %127, label %128, label %415

128:                                              ; preds = %126
  %129 = fneg double %118
  br label %415

130:                                              ; preds = %114, %110
  %131 = lshr i32 %5, 31
  %132 = add nsw i32 %131, -1
  %133 = or i32 %111, %132
  %134 = icmp eq i32 %133, 0
  br i1 %134, label %135, label %138

135:                                              ; preds = %130
  %136 = fsub double %0, %0
  %137 = fdiv double %136, %136
  br label %415

138:                                              ; preds = %130
  %139 = add nsw i32 %111, -1
  %140 = or i32 %139, %132
  %141 = icmp eq i32 %140, 0
  %142 = icmp samesign ugt i32 %12, 1107296256
  br i1 %142, label %143, label %186

143:                                              ; preds = %138
  %144 = icmp samesign ugt i32 %12, 1139802112
  br i1 %144, label %145, label %152

145:                                              ; preds = %143
  %146 = icmp samesign ult i32 %11, 1072693248
  br i1 %146, label %147, label %149

147:                                              ; preds = %145
  %148 = icmp slt i64 %7, 0
  br i1 %148, label %415, label %151

149:                                              ; preds = %145
  %150 = icmp sgt i32 %9, 0
  br i1 %150, label %415, label %151

151:                                              ; preds = %147, %149
  br label %415

152:                                              ; preds = %143
  %153 = icmp samesign ult i32 %11, 1072693247
  br i1 %153, label %154, label %160

154:                                              ; preds = %152
  %155 = icmp slt i64 %7, 0
  br i1 %155, label %156, label %158

156:                                              ; preds = %154
  %157 = select i1 %141, double -inf, double +inf
  br label %415

158:                                              ; preds = %154
  %159 = select i1 %141, double -0.000000e+00, double 0.000000e+00
  br label %415

160:                                              ; preds = %152
  %161 = icmp samesign ugt i32 %11, 1072693248
  br i1 %161, label %162, label %168

162:                                              ; preds = %160
  %163 = icmp sgt i32 %9, 0
  br i1 %163, label %164, label %166

164:                                              ; preds = %162
  %165 = select i1 %141, double -inf, double +inf
  br label %415

166:                                              ; preds = %162
  %167 = select i1 %141, double -0.000000e+00, double 0.000000e+00
  br label %415

168:                                              ; preds = %160
  %169 = fadd double %112, -1.000000e+00
  %170 = fmul double %169, %169
  %171 = fmul double %169, 2.500000e-01
  %172 = fsub double f0x3FD5555555555555, %171
  %173 = fmul double %169, %172
  %174 = fsub double 5.000000e-01, %173
  %175 = fmul double %170, %174
  %176 = fmul double %169, f0x3FF7154760000000
  %177 = fmul double %169, f0x3E54AE0BF85DDF44
  %178 = fmul double %175, f0x3FF71547652B82FE
  %179 = fsub double %177, %178
  %180 = fadd double %176, %179
  %181 = bitcast double %180 to i64
  %182 = and i64 %181, -4294967296
  %183 = bitcast i64 %182 to double
  %184 = fsub double %183, %176
  %185 = fsub double %179, %184
  br label %295

186:                                              ; preds = %138
  %187 = icmp samesign ult i32 %11, 1048576
  %188 = fmul double %112, f0x4340000000000000
  %189 = bitcast double %188 to i64
  %190 = lshr i64 %189, 32
  %191 = trunc nuw i64 %190 to i32
  %192 = select i1 %187, i32 %191, i32 %11
  %193 = select i1 %187, double %188, double %112
  %194 = ashr i32 %192, 20
  %195 = select i1 %187, i32 -1076, i32 -1023
  %196 = add nsw i32 %195, %194
  %197 = and i32 %192, 1048575
  %198 = or disjoint i32 %197, 1072693248
  %199 = icmp samesign ult i32 %197, 235663
  br i1 %199, label %205, label %200

200:                                              ; preds = %186
  %201 = icmp samesign ult i32 %197, 767610
  br i1 %201, label %205, label %202

202:                                              ; preds = %200
  %203 = add nsw i32 %196, 1
  %204 = or disjoint i32 %197, 1071644672
  br label %205

205:                                              ; preds = %200, %186, %202
  %206 = phi i32 [ %204, %202 ], [ %198, %186 ], [ %198, %200 ]
  %207 = phi i32 [ %203, %202 ], [ %196, %186 ], [ %196, %200 ]
  %208 = phi i32 [ 0, %202 ], [ 0, %186 ], [ 1, %200 ]
  %209 = bitcast double %193 to i64
  %210 = zext nneg i32 %206 to i64
  %211 = shl nuw nsw i64 %210, 32
  %212 = and i64 %209, 4294967295
  %213 = or disjoint i64 %211, %212
  %214 = bitcast i64 %213 to double
  %215 = zext nneg i32 %208 to i64
  %216 = getelementptr inbounds nuw [8 x i8], ptr @bp, i64 %215
  %217 = load double, ptr %216, align 8, !tbaa !7
  %218 = fsub double %214, %217
  %219 = fadd double %217, %214
  %220 = fdiv double 1.000000e+00, %219
  %221 = fmul double %218, %220
  %222 = bitcast double %221 to i64
  %223 = and i64 %222, -4294967296
  %224 = bitcast i64 %223 to double
  %225 = lshr i32 %206, 1
  %226 = or i32 %225, 536870912
  %227 = add nuw nsw i32 %226, 524288
  %228 = shl nuw nsw i32 %208, 18
  %229 = add nuw nsw i32 %227, %228
  %230 = zext nneg i32 %229 to i64
  %231 = shl nuw nsw i64 %230, 32
  %232 = bitcast i64 %231 to double
  %233 = fsub double %217, %232
  %234 = fadd double %233, %214
  %235 = fmul double %232, %224
  %236 = fsub double %218, %235
  %237 = fmul double %234, %224
  %238 = fsub double %236, %237
  %239 = fmul double %220, %238
  %240 = fmul double %221, %221
  %241 = fmul double %240, %240
  %242 = fmul double %240, f0x3FCA7E284A454EEF
  %243 = fadd double %242, f0x3FCD864A93C9DB65
  %244 = fmul double %240, %243
  %245 = fadd double %244, f0x3FD17460A91D4101
  %246 = fmul double %240, %245
  %247 = fadd double %246, f0x3FD55555518F264D
  %248 = fmul double %240, %247
  %249 = fadd double %248, f0x3FDB6DB6DB6FABFF
  %250 = fmul double %240, %249
  %251 = fadd double %250, f0x3FE3333333333303
  %252 = fmul double %241, %251
  %253 = fadd double %221, %224
  %254 = fmul double %253, %239
  %255 = fadd double %254, %252
  %256 = fmul double %224, %224
  %257 = fadd double %256, 3.000000e+00
  %258 = fadd double %257, %255
  %259 = bitcast double %258 to i64
  %260 = and i64 %259, -4294967296
  %261 = bitcast i64 %260 to double
  %262 = fadd double %261, -3.000000e+00
  %263 = fsub double %262, %256
  %264 = fsub double %255, %263
  %265 = fmul double %224, %261
  %266 = fmul double %239, %261
  %267 = fmul double %221, %264
  %268 = fadd double %266, %267
  %269 = fadd double %265, %268
  %270 = bitcast double %269 to i64
  %271 = and i64 %270, -4294967296
  %272 = bitcast i64 %271 to double
  %273 = fsub double %272, %265
  %274 = fsub double %268, %273
  %275 = fmul double %272, f0x3FEEC709E0000000
  %276 = fmul double %272, f0x3E3E2FE0145B01F5
  %277 = fmul double %274, f0x3FEEC709DC3A03FD
  %278 = fsub double %277, %276
  %279 = getelementptr inbounds nuw [8 x i8], ptr @dp_l, i64 %215
  %280 = load double, ptr %279, align 8, !tbaa !7
  %281 = fadd double %280, %278
  %282 = sitofp i32 %207 to double
  %283 = fadd double %275, %281
  %284 = getelementptr inbounds nuw [8 x i8], ptr @dp_h, i64 %215
  %285 = load double, ptr %284, align 8, !tbaa !7
  %286 = fadd double %285, %283
  %287 = fadd double %286, %282
  %288 = bitcast double %287 to i64
  %289 = and i64 %288, -4294967296
  %290 = bitcast i64 %289 to double
  %291 = fsub double %290, %282
  %292 = fsub double %291, %285
  %293 = fsub double %292, %275
  %294 = fsub double %281, %293
  br label %295

295:                                              ; preds = %205, %168
  %296 = phi double [ %185, %168 ], [ %294, %205 ]
  %297 = phi double [ %183, %168 ], [ %290, %205 ]
  %298 = and i64 %7, -4294967296
  %299 = bitcast i64 %298 to double
  %300 = fsub double %1, %299
  %301 = fmul double %300, %297
  %302 = fmul double %1, %296
  %303 = fadd double %302, %301
  %304 = fmul double %297, %299
  %305 = fadd double %304, %303
  %306 = bitcast double %305 to i64
  %307 = lshr i64 %306, 32
  %308 = trunc nuw i64 %307 to i32
  %309 = trunc i64 %306 to i32
  %310 = icmp sgt i32 %308, 1083179007
  br i1 %310, label %311, label %323

311:                                              ; preds = %295
  %312 = add nsw i32 %308, -1083179008
  %313 = or i32 %312, %309
  %314 = icmp eq i32 %313, 0
  br i1 %314, label %317, label %315

315:                                              ; preds = %311
  %316 = select i1 %141, double -inf, double +inf
  br label %415

317:                                              ; preds = %311
  %318 = fadd double %303, f0x3C971547652B82FE
  %319 = fsub double %305, %304
  %320 = fcmp ogt double %318, %319
  br i1 %320, label %321, label %337

321:                                              ; preds = %317
  %322 = select i1 %141, double -inf, double +inf
  br label %415

323:                                              ; preds = %295
  %324 = and i32 %308, 2147482624
  %325 = icmp samesign ugt i32 %324, 1083231231
  br i1 %325, label %326, label %337

326:                                              ; preds = %323
  %327 = add nsw i32 %308, 1064252416
  %328 = or i32 %327, %309
  %329 = icmp eq i32 %328, 0
  br i1 %329, label %332, label %330

330:                                              ; preds = %326
  %331 = select i1 %141, double -0.000000e+00, double 0.000000e+00
  br label %415

332:                                              ; preds = %326
  %333 = fsub double %305, %304
  %334 = fcmp ugt double %303, %333
  br i1 %334, label %337, label %335

335:                                              ; preds = %332
  %336 = select i1 %141, double -0.000000e+00, double 0.000000e+00
  br label %415

337:                                              ; preds = %323, %332, %317
  %338 = and i32 %308, 2147483647
  %339 = icmp samesign ugt i32 %338, 1071644672
  br i1 %339, label %340, label %363

340:                                              ; preds = %337
  %341 = lshr i32 %338, 20
  %342 = add nsw i32 %341, -1022
  %343 = lshr i32 1048576, %342
  %344 = add nsw i32 %343, %308
  %345 = lshr i32 %344, 20
  %346 = and i32 %345, 2047
  %347 = add nsw i32 %346, -1023
  %348 = ashr i32 -1048576, %347
  %349 = and i32 %348, %344
  %350 = zext i32 %349 to i64
  %351 = shl nuw i64 %350, 32
  %352 = bitcast i64 %351 to double
  %353 = and i32 %344, 1048575
  %354 = or disjoint i32 %353, 1048576
  %355 = sub nsw i32 1043, %346
  %356 = lshr i32 %354, %355
  %357 = icmp slt i64 %306, 0
  %358 = sub nsw i32 0, %356
  %359 = select i1 %357, i32 %358, i32 %356
  %360 = fsub double %304, %352
  %361 = fadd double %303, %360
  %362 = bitcast double %361 to i64
  br label %363

363:                                              ; preds = %340, %337
  %364 = phi i64 [ %362, %340 ], [ %306, %337 ]
  %365 = phi i32 [ %359, %340 ], [ 0, %337 ]
  %366 = phi double [ %360, %340 ], [ %304, %337 ]
  %367 = and i64 %364, -4294967296
  %368 = bitcast i64 %367 to double
  %369 = fmul double %368, f0x3FE62E4300000000
  %370 = fsub double %368, %366
  %371 = fsub double %303, %370
  %372 = fmul double %371, f0x3FE62E42FEFA39EF
  %373 = fmul double %368, f0x3E205C610CA86C39
  %374 = fsub double %372, %373
  %375 = fadd double %369, %374
  %376 = fsub double %375, %369
  %377 = fsub double %374, %376
  %378 = fmul double %375, %375
  %379 = fmul double %378, f0x3E66376972BEA4D0
  %380 = fadd double %379, f0xBEBBBD41C5D26BF1
  %381 = fmul double %378, %380
  %382 = fadd double %381, f0x3F11566AAF25DE2C
  %383 = fmul double %378, %382
  %384 = fadd double %383, f0xBF66C16C16BEBD93
  %385 = fmul double %378, %384
  %386 = fadd double %385, f0x3FC555555555553E
  %387 = fmul double %378, %386
  %388 = fsub double %375, %387
  %389 = fmul double %375, %388
  %390 = fadd double %388, -2.000000e+00
  %391 = fdiv double %389, %390
  %392 = fmul double %375, %377
  %393 = fadd double %377, %392
  %394 = fsub double %391, %393
  %395 = fsub double %375, %394
  %396 = fadd double %395, 1.000000e+00
  %397 = bitcast double %396 to i64
  %398 = lshr i64 %397, 32
  %399 = trunc nuw i64 %398 to i32
  %400 = shl i32 %365, 20
  %401 = add nsw i32 %400, %399
  %402 = icmp slt i32 %401, 1048576
  br i1 %402, label %403, label %405

403:                                              ; preds = %363
  %404 = tail call double @scalbn(double noundef %396, i32 noundef %365) #5
  br label %411

405:                                              ; preds = %363
  %406 = zext nneg i32 %401 to i64
  %407 = shl nuw nsw i64 %406, 32
  %408 = and i64 %397, 4294967295
  %409 = or disjoint i64 %407, %408
  %410 = bitcast i64 %409 to double
  br label %411

411:                                              ; preds = %405, %403
  %412 = phi double [ %404, %403 ], [ %410, %405 ]
  %413 = fneg double %412
  %414 = select i1 %141, double %413, double %412
  br label %415

415:                                              ; preds = %149, %147, %164, %166, %156, %158, %151, %115, %126, %128, %123, %96, %80, %40, %15, %411, %335, %330, %321, %315, %135, %108, %102, %98, %89, %86, %47, %22
  %416 = phi double [ %23, %22 ], [ %336, %335 ], [ %48, %47 ], [ 1.000000e+00, %15 ], [ 1.000000e+00, %40 ], [ %88, %86 ], [ %92, %89 ], [ %99, %98 ], [ 1.000000e+00, %80 ], [ %103, %102 ], [ %109, %108 ], [ %0, %96 ], [ %137, %135 ], [ %118, %115 ], [ +inf, %149 ], [ 0.000000e+00, %151 ], [ %159, %158 ], [ %316, %315 ], [ %322, %321 ], [ %414, %411 ], [ %331, %330 ], [ %125, %123 ], [ %129, %128 ], [ %118, %126 ], [ %167, %166 ], [ +inf, %147 ], [ %157, %156 ], [ %165, %164 ]
  ret double %416
}

; Function Attrs: nounwind
define dso_local i32 @__ieee754_rem_pio2(double noundef %0, ptr noundef %1) local_unnamed_addr #2 {
  %3 = alloca [3 x double], align 16
  call void @llvm.lifetime.start.p0(ptr nonnull %3) #6
  %4 = bitcast double %0 to i64
  %5 = lshr i64 %4, 32
  %6 = trunc nuw i64 %5 to i32
  %7 = and i32 %6, 2147483647
  %8 = icmp samesign ult i32 %7, 1072243196
  br i1 %8, label %9, label %11

9:                                                ; preds = %2
  store double %0, ptr %1, align 8, !tbaa !7
  %10 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double 0.000000e+00, ptr %10, align 8, !tbaa !7
  br label %152

11:                                               ; preds = %2
  %12 = icmp samesign ult i32 %7, 1073928572
  br i1 %12, label %13, label %42

13:                                               ; preds = %11
  %14 = icmp sgt i32 %6, 0
  %15 = icmp eq i32 %7, 1073291771
  br i1 %14, label %16, label %29

16:                                               ; preds = %13
  %17 = fadd double %0, f0xBFF921FB54400000
  br i1 %15, label %23, label %18

18:                                               ; preds = %16
  %19 = fadd double %17, f0xBDD0B4611A626331
  store double %19, ptr %1, align 8, !tbaa !7
  %20 = fsub double %17, %19
  %21 = fadd double %20, f0xBDD0B4611A626331
  %22 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %21, ptr %22, align 8, !tbaa !7
  br label %152

23:                                               ; preds = %16
  %24 = fadd double %17, f0xBDD0B4611A600000
  %25 = fadd double %24, f0xBBA3198A2E037073
  store double %25, ptr %1, align 8, !tbaa !7
  %26 = fsub double %24, %25
  %27 = fadd double %26, f0xBBA3198A2E037073
  %28 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %27, ptr %28, align 8, !tbaa !7
  br label %152

29:                                               ; preds = %13
  %30 = fadd double %0, f0x3FF921FB54400000
  br i1 %15, label %36, label %31

31:                                               ; preds = %29
  %32 = fadd double %30, f0x3DD0B4611A626331
  store double %32, ptr %1, align 8, !tbaa !7
  %33 = fsub double %30, %32
  %34 = fadd double %33, f0x3DD0B4611A626331
  %35 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %34, ptr %35, align 8, !tbaa !7
  br label %152

36:                                               ; preds = %29
  %37 = fadd double %30, f0x3DD0B4611A600000
  %38 = fadd double %37, f0x3BA3198A2E037073
  store double %38, ptr %1, align 8, !tbaa !7
  %39 = fsub double %37, %38
  %40 = fadd double %39, f0x3BA3198A2E037073
  %41 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %40, ptr %41, align 8, !tbaa !7
  br label %152

42:                                               ; preds = %11
  %43 = icmp samesign ult i32 %7, 1094263292
  br i1 %43, label %44, label %109

44:                                               ; preds = %42
  %45 = tail call double @llvm.fabs.f64(double %0)
  %46 = fmul double %45, f0x3FE45F306DC9C883
  %47 = fadd double %46, 5.000000e-01
  %48 = fptosi double %47 to i32
  %49 = sitofp i32 %48 to double
  %50 = fmul nnan double %49, f0x3FF921FB54400000
  %51 = fsub double %45, %50
  %52 = fmul nnan double %49, f0x3DD0B4611A626331
  %53 = icmp slt i32 %48, 32
  br i1 %53, label %54, label %62

54:                                               ; preds = %44
  %55 = sext i32 %48 to i64
  %56 = getelementptr [4 x i8], ptr @npio2_hw, i64 %55
  %57 = getelementptr i8, ptr %56, i64 -4
  %58 = load i32, ptr %57, align 4, !tbaa !9
  %59 = icmp eq i32 %7, %58
  br i1 %59, label %62, label %60

60:                                               ; preds = %54
  %61 = fsub double %51, %52
  br label %93

62:                                               ; preds = %54, %44
  %63 = lshr i32 %7, 20
  %64 = fsub double %51, %52
  store double %64, ptr %1, align 8, !tbaa !7
  %65 = bitcast double %64 to i64
  %66 = lshr i64 %65, 52
  %67 = trunc nuw nsw i64 %66 to i32
  %68 = and i32 %67, 2047
  %69 = sub nsw i32 %63, %68
  %70 = icmp sgt i32 %69, 16
  br i1 %70, label %71, label %97

71:                                               ; preds = %62
  %72 = fmul nnan double %49, f0x3DD0B4611A600000
  %73 = fsub double %51, %72
  %74 = fmul nnan double %49, f0x3BA3198A2E037073
  %75 = fsub double %51, %73
  %76 = fsub double %75, %72
  %77 = fsub double %74, %76
  %78 = fsub double %73, %77
  store double %78, ptr %1, align 8, !tbaa !7
  %79 = bitcast double %78 to i64
  %80 = lshr i64 %79, 52
  %81 = trunc nuw nsw i64 %80 to i32
  %82 = and i32 %81, 2047
  %83 = sub nsw i32 %63, %82
  %84 = icmp sgt i32 %83, 49
  br i1 %84, label %85, label %97

85:                                               ; preds = %71
  %86 = fmul nnan double %49, f0x3BA3198A2E000000
  %87 = fsub double %73, %86
  %88 = fmul nnan double %49, f0x397B839A252049C1
  %89 = fsub double %73, %87
  %90 = fsub double %89, %86
  %91 = fsub double %88, %90
  %92 = fsub double %87, %91
  br label %93

93:                                               ; preds = %60, %85
  %94 = phi double [ %92, %85 ], [ %61, %60 ]
  %95 = phi double [ %87, %85 ], [ %51, %60 ]
  %96 = phi double [ %91, %85 ], [ %52, %60 ]
  store double %94, ptr %1, align 8, !tbaa !7
  br label %97

97:                                               ; preds = %93, %62, %71
  %98 = phi double [ %78, %71 ], [ %64, %62 ], [ %94, %93 ]
  %99 = phi double [ %73, %71 ], [ %51, %62 ], [ %95, %93 ]
  %100 = phi double [ %77, %71 ], [ %52, %62 ], [ %96, %93 ]
  %101 = fsub double %99, %98
  %102 = fsub double %101, %100
  %103 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %102, ptr %103, align 8, !tbaa !7
  %104 = icmp slt i64 %4, 0
  br i1 %104, label %105, label %152

105:                                              ; preds = %97
  %106 = fneg double %98
  store double %106, ptr %1, align 8, !tbaa !7
  %107 = fneg double %102
  store double %107, ptr %103, align 8, !tbaa !7
  %108 = sub nsw i32 0, %48
  br label %152

109:                                              ; preds = %42
  %110 = icmp samesign ugt i32 %7, 2146435071
  br i1 %110, label %111, label %114

111:                                              ; preds = %109
  %112 = fsub double %0, %0
  %113 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %112, ptr %113, align 8, !tbaa !7
  store double %112, ptr %1, align 8, !tbaa !7
  br label %152

114:                                              ; preds = %109
  %115 = and i64 %4, 4294967295
  %116 = lshr i32 %7, 20
  %117 = add nsw i32 %116, -1046
  %118 = shl nsw i32 %117, 20
  %119 = sub nsw i32 %7, %118
  %120 = zext nneg i32 %119 to i64
  %121 = shl nuw nsw i64 %120, 32
  %122 = or disjoint i64 %121, %115
  %123 = bitcast i64 %122 to double
  %124 = fptosi double %123 to i32
  %125 = sitofp i32 %124 to double
  store double %125, ptr %3, align 16, !tbaa !7
  %126 = fsub double %123, %125
  %127 = fmul double %126, f0x4170000000000000
  %128 = fptosi double %127 to i32
  %129 = sitofp i32 %128 to double
  %130 = getelementptr inbounds nuw i8, ptr %3, i64 8
  store double %129, ptr %130, align 8, !tbaa !7
  %131 = fsub double %127, %129
  %132 = fmul double %131, f0x4170000000000000
  %133 = getelementptr inbounds nuw i8, ptr %3, i64 16
  store double %132, ptr %133, align 16, !tbaa !7
  br label %134

134:                                              ; preds = %134, %114
  %135 = phi i64 [ %140, %134 ], [ 3, %114 ]
  %136 = getelementptr [8 x i8], ptr %3, i64 %135
  %137 = getelementptr i8, ptr %136, i64 -8
  %138 = load double, ptr %137, align 8, !tbaa !7
  %139 = fcmp oeq double %138, 0.000000e+00
  %140 = add nsw i64 %135, -1
  br i1 %139, label %134, label %141, !llvm.loop !10

141:                                              ; preds = %134
  %142 = trunc nsw i64 %135 to i32
  %143 = call i32 @__kernel_rem_pio2(ptr noundef nonnull %3, ptr noundef %1, i32 noundef %117, i32 noundef %142, i32 noundef 2, ptr noundef nonnull @two_over_pi) #5
  %144 = icmp slt i64 %4, 0
  br i1 %144, label %145, label %152

145:                                              ; preds = %141
  %146 = load double, ptr %1, align 8, !tbaa !7
  %147 = fneg double %146
  store double %147, ptr %1, align 8, !tbaa !7
  %148 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %149 = load double, ptr %148, align 8, !tbaa !7
  %150 = fneg double %149
  store double %150, ptr %148, align 8, !tbaa !7
  %151 = sub nsw i32 0, %143
  br label %152

152:                                              ; preds = %141, %97, %31, %36, %18, %23, %145, %111, %105, %9
  %153 = phi i32 [ 0, %9 ], [ %48, %97 ], [ 1, %18 ], [ %108, %105 ], [ -1, %31 ], [ 0, %111 ], [ %151, %145 ], [ 1, %23 ], [ -1, %36 ], [ %143, %141 ]
  call void @llvm.lifetime.end.p0(ptr nonnull %3) #6
  ret i32 %153
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(ptr captures(none)) #3

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(ptr captures(none)) #3

; Function Attrs: nounwind
define dso_local double @__ieee754_sinh(double noundef %0) local_unnamed_addr #2 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp samesign ugt i32 %5, 2146435071
  br i1 %6, label %7, label %9

7:                                                ; preds = %1
  %8 = fadd double %0, %0
  br label %54

9:                                                ; preds = %1
  %10 = tail call double @llvm.copysign.f64(double 5.000000e-01, double %0)
  %11 = icmp samesign ult i32 %5, 1077280768
  br i1 %11, label %12, label %33

12:                                               ; preds = %9
  %13 = icmp samesign ult i32 %5, 1043333120
  %14 = fadd double %0, f0x7FAC7B1F3CAC7433
  %15 = fcmp ogt double %14, 1.000000e+00
  %16 = and i1 %15, %13
  br i1 %16, label %54, label %17

17:                                               ; preds = %12
  %18 = tail call double @llvm.fabs.f64(double %0)
  %19 = tail call double @expm1(double noundef %18) #5
  %20 = icmp samesign ult i32 %5, 1072693248
  br i1 %20, label %21, label %28

21:                                               ; preds = %17
  %22 = fmul double %19, 2.000000e+00
  %23 = fmul double %19, %19
  %24 = fadd double %19, 1.000000e+00
  %25 = fdiv double %23, %24
  %26 = fsub double %22, %25
  %27 = fmul double %10, %26
  br label %54

28:                                               ; preds = %17
  %29 = fadd double %19, 1.000000e+00
  %30 = fdiv double %19, %29
  %31 = fadd double %19, %30
  %32 = fmul double %10, %31
  br label %54

33:                                               ; preds = %9
  %34 = icmp samesign ult i32 %5, 1082535490
  br i1 %34, label %35, label %39

35:                                               ; preds = %33
  %36 = tail call double @llvm.fabs.f64(double %0)
  %37 = tail call double @__ieee754_exp(double noundef %36) #5
  %38 = fmul double %10, %37
  br label %54

39:                                               ; preds = %33
  %40 = icmp samesign ult i32 %5, 1082536910
  br i1 %40, label %46, label %41

41:                                               ; preds = %39
  %42 = trunc i64 %2 to i32
  %43 = icmp eq i32 %5, 1082536910
  %44 = icmp ult i32 %42, -1883637634
  %45 = and i1 %44, %43
  br i1 %45, label %46, label %52

46:                                               ; preds = %41, %39
  %47 = tail call double @llvm.fabs.f64(double %0)
  %48 = fmul double %47, 5.000000e-01
  %49 = tail call double @__ieee754_exp(double noundef %48) #5
  %50 = fmul double %10, %49
  %51 = fmul double %49, %50
  br label %54

52:                                               ; preds = %41
  %53 = fmul double %0, f0x7FAC7B1F3CAC7433
  br label %54

54:                                               ; preds = %12, %52, %46, %35, %28, %21, %7
  %55 = phi double [ %8, %7 ], [ %53, %52 ], [ %27, %21 ], [ %32, %28 ], [ %38, %35 ], [ %51, %46 ], [ %0, %12 ]
  ret double %55
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @__ieee754_acosf(float noundef %0) local_unnamed_addr #0 {
  %2 = bitcast float %0 to i32
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp eq i32 %4, 1065353216
  br i1 %5, label %6, label %9

6:                                                ; preds = %1
  %7 = icmp sgt i32 %2, 0
  %8 = select i1 %7, float 0.000000e+00, float f0x40490FDB
  br label %110

9:                                                ; preds = %1
  %10 = icmp samesign ugt i32 %4, 1065353216
  br i1 %10, label %11, label %14

11:                                               ; preds = %9
  %12 = fsub float %0, %0
  %13 = fdiv float %12, %12
  br label %110

14:                                               ; preds = %9
  %15 = icmp samesign ult i32 %4, 1056964608
  br i1 %15, label %16, label %44

16:                                               ; preds = %14
  %17 = icmp samesign ult i32 %4, 587202561
  br i1 %17, label %110, label %18

18:                                               ; preds = %16
  %19 = fmul float %0, %0
  %20 = fmul float %19, f0x3811EF08
  %21 = fadd float %20, 7.915350e-04
  %22 = fmul float %19, %21
  %23 = fadd float %22, f0xBD241146
  %24 = fmul float %19, %23
  %25 = fadd float %24, f0x3E4E0AA8
  %26 = fmul float %19, %25
  %27 = fadd float %26, f0xBEA6B090
  %28 = fmul float %19, %27
  %29 = fadd float %28, f0x3E2AAAAB
  %30 = fmul float %19, %29
  %31 = fmul float %19, f0x3D9DC62E
  %32 = fadd float %31, f0xBF303361
  %33 = fmul float %19, %32
  %34 = fadd float %33, f0x4001572D
  %35 = fmul float %19, %34
  %36 = fadd float %35, f0xC019D139
  %37 = fmul float %19, %36
  %38 = fadd float %37, 1.000000e+00
  %39 = fdiv float %30, %38
  %40 = fmul float %0, %39
  %41 = fsub float f0x33A22168, %40
  %42 = fsub float %41, %0
  %43 = fadd float %42, f0x3FC90FDA
  br label %110

44:                                               ; preds = %14
  %45 = icmp slt i32 %2, 0
  br i1 %45, label %46, label %75

46:                                               ; preds = %44
  %47 = fadd float %0, 1.000000e+00
  %48 = fmul float %47, 5.000000e-01
  %49 = fmul float %48, f0x3811EF08
  %50 = fadd float %49, 7.915350e-04
  %51 = fmul float %48, %50
  %52 = fadd float %51, f0xBD241146
  %53 = fmul float %48, %52
  %54 = fadd float %53, f0x3E4E0AA8
  %55 = fmul float %48, %54
  %56 = fadd float %55, f0xBEA6B090
  %57 = fmul float %48, %56
  %58 = fadd float %57, f0x3E2AAAAB
  %59 = fmul float %48, %58
  %60 = fmul float %48, f0x3D9DC62E
  %61 = fadd float %60, f0xBF303361
  %62 = fmul float %48, %61
  %63 = fadd float %62, f0x4001572D
  %64 = fmul float %48, %63
  %65 = fadd float %64, f0xC019D139
  %66 = fmul float %48, %65
  %67 = fadd float %66, 1.000000e+00
  %68 = tail call float @llvm.sqrt.f32(float %48)
  %69 = fdiv float %59, %67
  %70 = fmul float %68, %69
  %71 = fadd float %70, f0xB3A22168
  %72 = fadd float %68, %71
  %73 = fmul float %72, 2.000000e+00
  %74 = fsub float f0x40490FDA, %73
  br label %110

75:                                               ; preds = %44
  %76 = fsub float 1.000000e+00, %0
  %77 = fmul float %76, 5.000000e-01
  %78 = tail call float @llvm.sqrt.f32(float %77)
  %79 = bitcast float %78 to i32
  %80 = and i32 %79, -4096
  %81 = bitcast i32 %80 to float
  %82 = fmul float %81, %81
  %83 = fsub float %77, %82
  %84 = fadd float %78, %81
  %85 = fdiv float %83, %84
  %86 = fmul float %77, f0x3811EF08
  %87 = fadd float %86, 7.915350e-04
  %88 = fmul float %77, %87
  %89 = fadd float %88, f0xBD241146
  %90 = fmul float %77, %89
  %91 = fadd float %90, f0x3E4E0AA8
  %92 = fmul float %77, %91
  %93 = fadd float %92, f0xBEA6B090
  %94 = fmul float %77, %93
  %95 = fadd float %94, f0x3E2AAAAB
  %96 = fmul float %77, %95
  %97 = fmul float %77, f0x3D9DC62E
  %98 = fadd float %97, f0xBF303361
  %99 = fmul float %77, %98
  %100 = fadd float %99, f0x4001572D
  %101 = fmul float %77, %100
  %102 = fadd float %101, f0xC019D139
  %103 = fmul float %77, %102
  %104 = fadd float %103, 1.000000e+00
  %105 = fdiv float %96, %104
  %106 = fmul float %78, %105
  %107 = fadd float %85, %106
  %108 = fadd float %107, %81
  %109 = fmul float %108, 2.000000e+00
  br label %110

110:                                              ; preds = %16, %6, %75, %46, %18, %11
  %111 = phi float [ %8, %6 ], [ %109, %75 ], [ %13, %11 ], [ %74, %46 ], [ %43, %18 ], [ f0x3FC90FDB, %16 ]
  ret float %111
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fabs.f32(float) #1

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.sqrt.f32(float) #1

; Function Attrs: nounwind
define dso_local float @__ieee754_acoshf(float noundef %0) local_unnamed_addr #2 {
  %2 = bitcast float %0 to i32
  %3 = icmp slt i32 %2, 1065353216
  br i1 %3, label %4, label %7

4:                                                ; preds = %1
  %5 = fsub float %0, %0
  %6 = fdiv float %5, %5
  br label %37

7:                                                ; preds = %1
  %8 = icmp samesign ugt i32 %2, 1300234239
  br i1 %8, label %9, label %16

9:                                                ; preds = %7
  %10 = icmp samesign ult i32 %2, 2139095040
  br i1 %10, label %13, label %11

11:                                               ; preds = %9
  %12 = fadd float %0, %0
  br label %37

13:                                               ; preds = %9
  %14 = tail call float @__ieee754_logf(float noundef %0) #5
  %15 = fadd float %14, f0x3F317218
  br label %37

16:                                               ; preds = %7
  %17 = icmp eq i32 %2, 1065353216
  br i1 %17, label %37, label %18

18:                                               ; preds = %16
  %19 = icmp samesign ugt i32 %2, 1073741824
  br i1 %19, label %20, label %29

20:                                               ; preds = %18
  %21 = fmul float %0, %0
  %22 = fmul float %0, 2.000000e+00
  %23 = fadd float %21, -1.000000e+00
  %24 = tail call float @llvm.sqrt.f32(float %23)
  %25 = fadd float %0, %24
  %26 = fdiv float 1.000000e+00, %25
  %27 = fsub float %22, %26
  %28 = tail call float @__ieee754_logf(float noundef %27) #5
  br label %37

29:                                               ; preds = %18
  %30 = fadd float %0, -1.000000e+00
  %31 = fmul float %30, 2.000000e+00
  %32 = fmul float %30, %30
  %33 = fadd float %31, %32
  %34 = tail call float @llvm.sqrt.f32(float %33)
  %35 = fadd float %30, %34
  %36 = tail call float @log1pf(float noundef %35) #5
  br label %37

37:                                               ; preds = %16, %29, %20, %13, %11, %4
  %38 = phi float [ %6, %4 ], [ %15, %13 ], [ %12, %11 ], [ %36, %29 ], [ %28, %20 ], [ 0.000000e+00, %16 ]
  ret float %38
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @__ieee754_asinf(float noundef %0) local_unnamed_addr #0 {
  %2 = bitcast float %0 to i32
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp eq i32 %4, 1065353216
  br i1 %5, label %6, label %10

6:                                                ; preds = %1
  %7 = fmul float %0, f0x3FC90FDB
  %8 = fmul float %0, f0x333BBD2E
  %9 = fsub float %7, %8
  br label %100

10:                                               ; preds = %1
  %11 = icmp samesign ugt i32 %4, 1065353216
  br i1 %11, label %12, label %15

12:                                               ; preds = %10
  %13 = fsub float %0, %0
  %14 = fdiv float %13, %13
  br label %100

15:                                               ; preds = %10
  %16 = icmp samesign ult i32 %4, 1056964608
  br i1 %16, label %17, label %46

17:                                               ; preds = %15
  %18 = icmp samesign ult i32 %4, 838860800
  br i1 %18, label %19, label %22

19:                                               ; preds = %17
  %20 = fadd float %0, 1.000000e+30
  %21 = fcmp ogt float %20, 1.000000e+00
  br i1 %21, label %100, label %46

22:                                               ; preds = %17
  %23 = fmul float %0, %0
  %24 = fmul float %23, f0x3811EF08
  %25 = fadd float %24, 7.915350e-04
  %26 = fmul float %23, %25
  %27 = fadd float %26, f0xBD241146
  %28 = fmul float %23, %27
  %29 = fadd float %28, f0x3E4E0AA8
  %30 = fmul float %23, %29
  %31 = fadd float %30, f0xBEA6B090
  %32 = fmul float %23, %31
  %33 = fadd float %32, f0x3E2AAAAB
  %34 = fmul float %23, %33
  %35 = fmul float %23, f0x3D9DC62E
  %36 = fadd float %35, f0xBF303361
  %37 = fmul float %23, %36
  %38 = fadd float %37, f0x4001572D
  %39 = fmul float %23, %38
  %40 = fadd float %39, f0xC019D139
  %41 = fmul float %23, %40
  %42 = fadd float %41, 1.000000e+00
  %43 = fdiv float %34, %42
  %44 = fmul float %0, %43
  %45 = fadd float %0, %44
  br label %100

46:                                               ; preds = %19, %15
  %47 = fsub float 1.000000e+00, %3
  %48 = fmul float %47, 5.000000e-01
  %49 = fmul float %48, f0x3811EF08
  %50 = fadd float %49, 7.915350e-04
  %51 = fmul float %48, %50
  %52 = fadd float %51, f0xBD241146
  %53 = fmul float %48, %52
  %54 = fadd float %53, f0x3E4E0AA8
  %55 = fmul float %48, %54
  %56 = fadd float %55, f0xBEA6B090
  %57 = fmul float %48, %56
  %58 = fadd float %57, f0x3E2AAAAB
  %59 = fmul float %48, %58
  %60 = fmul float %48, f0x3D9DC62E
  %61 = fadd float %60, f0xBF303361
  %62 = fmul float %48, %61
  %63 = fadd float %62, f0x4001572D
  %64 = fmul float %48, %63
  %65 = fadd float %64, f0xC019D139
  %66 = fmul float %48, %65
  %67 = fadd float %66, 1.000000e+00
  %68 = tail call float @llvm.sqrt.f32(float %48)
  %69 = icmp samesign ugt i32 %4, 1064933785
  br i1 %69, label %70, label %77

70:                                               ; preds = %46
  %71 = fdiv float %59, %67
  %72 = fmul float %68, %71
  %73 = fadd float %68, %72
  %74 = fmul float %73, 2.000000e+00
  %75 = fadd float %74, f0x333BBD2E
  %76 = fsub float f0x3FC90FDB, %75
  br label %95

77:                                               ; preds = %46
  %78 = bitcast float %68 to i32
  %79 = and i32 %78, -4096
  %80 = bitcast i32 %79 to float
  %81 = fmul float %80, %80
  %82 = fsub float %48, %81
  %83 = fadd float %68, %80
  %84 = fdiv float %82, %83
  %85 = fdiv float %59, %67
  %86 = fmul float %68, 2.000000e+00
  %87 = fmul float %86, %85
  %88 = fmul float %84, 2.000000e+00
  %89 = fsub float f0xB33BBD2E, %88
  %90 = fmul float %80, 2.000000e+00
  %91 = fsub float f0x3F490FDB, %90
  %92 = fsub float %89, %87
  %93 = fadd float %91, %92
  %94 = fadd float %93, f0x3F490FDB
  br label %95

95:                                               ; preds = %77, %70
  %96 = phi float [ %76, %70 ], [ %94, %77 ]
  %97 = icmp sgt i32 %2, 0
  br i1 %97, label %100, label %98

98:                                               ; preds = %95
  %99 = fneg float %96
  br label %100

100:                                              ; preds = %95, %19, %98, %22, %12, %6
  %101 = phi float [ %9, %6 ], [ %14, %12 ], [ %45, %22 ], [ %0, %19 ], [ %99, %98 ], [ %96, %95 ]
  ret float %101
}

; Function Attrs: nounwind
define dso_local float @__ieee754_atan2f(float noundef %0, float noundef %1) local_unnamed_addr #2 {
  %3 = bitcast float %1 to i32
  %4 = tail call float @llvm.fabs.f32(float %1)
  %5 = bitcast float %4 to i32
  %6 = bitcast float %0 to i32
  %7 = tail call float @llvm.fabs.f32(float %0)
  %8 = bitcast float %7 to i32
  %9 = icmp samesign ugt i32 %5, 2139095040
  %10 = icmp samesign ugt i32 %8, 2139095040
  %11 = select i1 %9, i1 true, i1 %10
  br i1 %11, label %12, label %14

12:                                               ; preds = %2
  %13 = fadd float %0, %1
  br label %65

14:                                               ; preds = %2
  %15 = icmp eq i32 %3, 1065353216
  br i1 %15, label %16, label %18

16:                                               ; preds = %14
  %17 = tail call float @atanf(float noundef %0) #5
  br label %65

18:                                               ; preds = %14
  %19 = lshr i32 %6, 31
  %20 = lshr i32 %3, 30
  %21 = and i32 %20, 2
  %22 = or disjoint i32 %21, %19
  %23 = icmp eq i32 %8, 0
  br i1 %23, label %24, label %26

24:                                               ; preds = %18
  switch i32 %22, label %25 [
    i32 0, label %65
    i32 1, label %65
    i32 2, label %37
    i32 3, label %38
  ]

25:                                               ; preds = %55, %35, %31, %24
  unreachable

26:                                               ; preds = %18
  switch i32 %5, label %39 [
    i32 0, label %27
    i32 2139095040, label %29
  ]

27:                                               ; preds = %26
  %28 = tail call float @llvm.copysign.f32(float f0x3FC90FDB, float %0)
  br label %65

29:                                               ; preds = %26
  %30 = icmp eq i32 %8, 2139095040
  br i1 %30, label %31, label %35

31:                                               ; preds = %29
  switch i32 %22, label %25 [
    i32 0, label %65
    i32 1, label %32
    i32 2, label %33
    i32 3, label %34
  ]

32:                                               ; preds = %31
  br label %65

33:                                               ; preds = %31
  br label %65

34:                                               ; preds = %31
  br label %65

35:                                               ; preds = %29
  switch i32 %22, label %25 [
    i32 0, label %65
    i32 1, label %36
    i32 2, label %37
    i32 3, label %38
  ]

36:                                               ; preds = %35
  br label %65

37:                                               ; preds = %24, %35
  br label %65

38:                                               ; preds = %24, %35
  br label %65

39:                                               ; preds = %26
  %40 = icmp eq i32 %8, 2139095040
  br i1 %40, label %41, label %43

41:                                               ; preds = %39
  %42 = tail call float @llvm.copysign.f32(float f0x3FC90FDB, float %0)
  br label %65

43:                                               ; preds = %39
  %44 = sub nsw i32 %8, %5
  %45 = ashr i32 %44, 23
  %46 = icmp sgt i32 %45, 60
  br i1 %46, label %55, label %47

47:                                               ; preds = %43
  %48 = icmp slt i32 %3, 0
  %49 = icmp slt i32 %45, -60
  %50 = and i1 %48, %49
  br i1 %50, label %55, label %51

51:                                               ; preds = %47
  %52 = fdiv float %0, %1
  %53 = tail call float @llvm.fabs.f32(float %52)
  %54 = tail call float @atanf(float noundef %53) #5
  br label %55

55:                                               ; preds = %47, %43, %51
  %56 = phi float [ %54, %51 ], [ f0x3FC90FDB, %43 ], [ 0.000000e+00, %47 ]
  switch i32 %22, label %25 [
    i32 0, label %65
    i32 1, label %57
    i32 2, label %59
    i32 3, label %62
  ]

57:                                               ; preds = %55
  %58 = fneg float %56
  br label %65

59:                                               ; preds = %55
  %60 = fadd float %56, f0x33BBBD2E
  %61 = fsub float f0x40490FDB, %60
  br label %65

62:                                               ; preds = %55
  %63 = fadd float %56, f0x33BBBD2E
  %64 = fadd float %63, f0xC0490FDB
  br label %65

65:                                               ; preds = %55, %35, %31, %24, %24, %62, %59, %57, %41, %38, %37, %36, %34, %33, %32, %27, %16, %12
  %66 = phi float [ %13, %12 ], [ %17, %16 ], [ %28, %27 ], [ %42, %41 ], [ %64, %62 ], [ 0.000000e+00, %35 ], [ %58, %57 ], [ %61, %59 ], [ %0, %24 ], [ f0xBF490FDB, %32 ], [ f0x4016CBE4, %33 ], [ f0xC016CBE4, %34 ], [ f0x3F490FDB, %31 ], [ -0.000000e+00, %36 ], [ f0x40490FDB, %37 ], [ f0xC0490FDB, %38 ], [ %0, %24 ], [ %56, %55 ]
  ret float %66
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.copysign.f32(float, float) #1

; Function Attrs: nounwind
define dso_local float @__ieee754_atanhf(float noundef %0) local_unnamed_addr #2 {
  %2 = bitcast float %0 to i32
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp samesign ugt i32 %4, 1065353216
  br i1 %5, label %6, label %9

6:                                                ; preds = %1
  %7 = fsub float %0, %0
  %8 = fdiv float %7, %7
  br label %36

9:                                                ; preds = %1
  %10 = icmp eq i32 %4, 1065353216
  br i1 %10, label %11, label %13

11:                                               ; preds = %9
  %12 = fdiv float %0, 0.000000e+00
  br label %36

13:                                               ; preds = %9
  %14 = icmp samesign ult i32 %4, 830472192
  %15 = fadd float %0, 1.000000e+30
  %16 = fcmp ogt float %15, 0.000000e+00
  %17 = and i1 %16, %14
  br i1 %17, label %36, label %18

18:                                               ; preds = %13
  %19 = icmp samesign ult i32 %4, 1056964608
  %20 = fadd float %3, %3
  br i1 %19, label %21, label %26

21:                                               ; preds = %18
  %22 = fmul float %3, %20
  %23 = fsub float 1.000000e+00, %3
  %24 = fdiv float %22, %23
  %25 = fadd float %20, %24
  br label %29

26:                                               ; preds = %18
  %27 = fsub float 1.000000e+00, %3
  %28 = fdiv float %20, %27
  br label %29

29:                                               ; preds = %26, %21
  %30 = phi float [ %28, %26 ], [ %25, %21 ]
  %31 = tail call float @log1pf(float noundef %30) #5
  %32 = fmul float %31, 5.000000e-01
  %33 = icmp sgt i32 %2, -1
  br i1 %33, label %36, label %34

34:                                               ; preds = %29
  %35 = fneg float %32
  br label %36

36:                                               ; preds = %29, %13, %34, %11, %6
  %37 = phi float [ %8, %6 ], [ %12, %11 ], [ %35, %34 ], [ %0, %13 ], [ %32, %29 ]
  ret float %37
}

; Function Attrs: nounwind
define dso_local float @__ieee754_coshf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @llvm.fabs.f32(float %0)
  %3 = bitcast float %2 to i32
  %4 = icmp samesign ult i32 %3, 2139095040
  br i1 %4, label %7, label %5

5:                                                ; preds = %1
  %6 = fmul float %0, %0
  br label %37

7:                                                ; preds = %1
  %8 = icmp samesign ult i32 %3, 1051816472
  br i1 %8, label %9, label %18

9:                                                ; preds = %7
  %10 = tail call float @expm1f(float noundef %2) #5
  %11 = fadd float %10, 1.000000e+00
  %12 = icmp samesign ult i32 %3, 603979776
  br i1 %12, label %37, label %13

13:                                               ; preds = %9
  %14 = fmul float %10, %10
  %15 = fadd float %11, %11
  %16 = fdiv float %14, %15
  %17 = fadd float %16, 1.000000e+00
  br label %37

18:                                               ; preds = %7
  %19 = icmp samesign ult i32 %3, 1102053376
  br i1 %19, label %20, label %25

20:                                               ; preds = %18
  %21 = tail call float @__ieee754_expf(float noundef %2) #5
  %22 = fmul float %21, 5.000000e-01
  %23 = fdiv float 5.000000e-01, %21
  %24 = fadd float %22, %23
  br label %37

25:                                               ; preds = %18
  %26 = icmp samesign ult i32 %3, 1118925336
  br i1 %26, label %27, label %30

27:                                               ; preds = %25
  %28 = tail call float @__ieee754_expf(float noundef %2) #5
  %29 = fmul float %28, 5.000000e-01
  br label %37

30:                                               ; preds = %25
  %31 = icmp samesign ult i32 %3, 1119016189
  br i1 %31, label %32, label %37

32:                                               ; preds = %30
  %33 = fmul float %2, 5.000000e-01
  %34 = tail call float @__ieee754_expf(float noundef %33) #5
  %35 = fmul float %34, 5.000000e-01
  %36 = fmul float %34, %35
  br label %37

37:                                               ; preds = %30, %9, %32, %27, %20, %13, %5
  %38 = phi float [ %6, %5 ], [ %17, %13 ], [ %24, %20 ], [ %29, %27 ], [ %36, %32 ], [ %11, %9 ], [ +inf, %30 ]
  ret float %38
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @__ieee754_expf(float noundef %0) local_unnamed_addr #0 {
  %2 = bitcast float %0 to i32
  %3 = lshr i32 %2, 31
  %4 = tail call float @llvm.fabs.f32(float %0)
  %5 = bitcast float %4 to i32
  %6 = icmp samesign ugt i32 %5, 2139095040
  br i1 %6, label %7, label %9

7:                                                ; preds = %1
  %8 = fadd float %0, %0
  br label %95

9:                                                ; preds = %1
  %10 = icmp eq i32 %5, 2139095040
  br i1 %10, label %11, label %14

11:                                               ; preds = %9
  %12 = icmp sgt i32 %2, -1
  %13 = select i1 %12, float %0, float 0.000000e+00
  br label %95

14:                                               ; preds = %9
  %15 = icmp sgt i32 %2, 1118925335
  br i1 %15, label %95, label %16

16:                                               ; preds = %14
  %17 = icmp slt i32 %2, 0
  %18 = icmp samesign ugt i32 %5, 1120924085
  %19 = select i1 %17, i1 %18, i1 false
  br i1 %19, label %95, label %20

20:                                               ; preds = %16
  %21 = icmp samesign ugt i32 %5, 1051816472
  br i1 %21, label %22, label %48

22:                                               ; preds = %20
  %23 = icmp samesign ult i32 %5, 1065686418
  br i1 %23, label %24, label %32

24:                                               ; preds = %22
  %25 = zext nneg i32 %3 to i64
  %26 = getelementptr inbounds nuw [4 x i8], ptr @ln2HI.7, i64 %25
  %27 = load float, ptr %26, align 4, !tbaa !12
  %28 = getelementptr inbounds nuw [4 x i8], ptr @ln2LO.8, i64 %25
  %29 = load float, ptr %28, align 4, !tbaa !12
  %30 = xor i32 %3, 1
  %31 = sub nsw i32 %30, %3
  br label %42

32:                                               ; preds = %22
  %33 = fmul float %0, f0x3FB8AA3B
  %34 = zext nneg i32 %3 to i64
  %35 = getelementptr inbounds nuw [4 x i8], ptr @halF.9, i64 %34
  %36 = load float, ptr %35, align 4, !tbaa !12
  %37 = fadd float %33, %36
  %38 = fptosi float %37 to i32
  %39 = sitofp i32 %38 to float
  %40 = fmul nnan float %39, f0x3F317180
  %41 = fmul nnan float %39, f0x3717F7D1
  br label %42

42:                                               ; preds = %32, %24
  %43 = phi i32 [ %31, %24 ], [ %38, %32 ]
  %44 = phi float [ %29, %24 ], [ %41, %32 ]
  %45 = phi float [ %27, %24 ], [ %40, %32 ]
  %46 = fsub float %0, %45
  %47 = fsub float %46, %44
  br label %55

48:                                               ; preds = %20
  %49 = icmp samesign ult i32 %5, 872415232
  %50 = fadd float %0, 1.000000e+30
  %51 = fcmp ogt float %50, 1.000000e+00
  %52 = and i1 %51, %49
  br i1 %52, label %53, label %55

53:                                               ; preds = %48
  %54 = fadd float %0, 1.000000e+00
  br label %95

55:                                               ; preds = %48, %42
  %56 = phi i32 [ %43, %42 ], [ 0, %48 ]
  %57 = phi float [ %44, %42 ], [ undef, %48 ]
  %58 = phi float [ %46, %42 ], [ undef, %48 ]
  %59 = phi float [ %47, %42 ], [ %0, %48 ]
  %60 = fmul float %59, %59
  %61 = fmul float %60, f0x3331BB4C
  %62 = fadd float %61, f0xB5DDEA0E
  %63 = fmul float %60, %62
  %64 = fadd float %63, f0x388AB355
  %65 = fmul float %60, %64
  %66 = fadd float %65, f0xBB360B61
  %67 = fmul float %60, %66
  %68 = fadd float %67, f0x3E2AAAAB
  %69 = fmul float %60, %68
  %70 = fsub float %59, %69
  %71 = icmp eq i32 %56, 0
  %72 = fmul float %59, %70
  br i1 %71, label %73, label %78

73:                                               ; preds = %55
  %74 = fadd float %70, -2.000000e+00
  %75 = fdiv float %72, %74
  %76 = fsub float %59, %75
  %77 = fadd float %76, 1.000000e+00
  br label %95

78:                                               ; preds = %55
  %79 = fsub float 2.000000e+00, %70
  %80 = fdiv float %72, %79
  %81 = fsub float %57, %80
  %82 = fsub float %58, %81
  %83 = fadd float %82, 1.000000e+00
  %84 = icmp sgt i32 %56, -126
  %85 = bitcast float %83 to i32
  %86 = shl i32 %56, 23
  br i1 %84, label %87, label %90

87:                                               ; preds = %78
  %88 = add i32 %86, %85
  %89 = bitcast i32 %88 to float
  br label %95

90:                                               ; preds = %78
  %91 = add i32 %86, 838860800
  %92 = add i32 %91, %85
  %93 = bitcast i32 %92 to float
  %94 = fmul float %93, f0x0D800000
  br label %95

95:                                               ; preds = %16, %14, %90, %87, %73, %53, %11, %7
  %96 = phi float [ %8, %7 ], [ %13, %11 ], [ %54, %53 ], [ +inf, %14 ], [ %77, %73 ], [ %89, %87 ], [ %94, %90 ], [ 0.000000e+00, %16 ]
  ret float %96
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @__ieee754_logf(float noundef %0) local_unnamed_addr #0 {
  %2 = bitcast float %0 to i32
  %3 = fcmp oeq float %0, 0.000000e+00
  br i1 %3, label %112, label %4

4:                                                ; preds = %1
  %5 = icmp slt i32 %2, 0
  br i1 %5, label %6, label %9

6:                                                ; preds = %4
  %7 = fsub float %0, %0
  %8 = fdiv float %7, 0.000000e+00
  br label %112

9:                                                ; preds = %4
  %10 = icmp samesign ult i32 %2, 2139095040
  br i1 %10, label %13, label %11

11:                                               ; preds = %9
  %12 = fadd float %0, %0
  br label %112

13:                                               ; preds = %9
  %14 = icmp samesign ult i32 %2, 8388608
  %15 = fmul float %0, f0x4C000000
  %16 = bitcast float %15 to i32
  %17 = select i1 %14, i32 %16, i32 %2
  %18 = ashr i32 %17, 23
  %19 = and i32 %17, 8388607
  %20 = add nuw nsw i32 %19, 4913952
  %21 = and i32 %20, 8388608
  %22 = or disjoint i32 %21, %19
  %23 = xor i32 %22, 1065353216
  %24 = bitcast i32 %23 to float
  %25 = lshr i32 %20, 23
  %26 = select i1 %14, i32 -152, i32 -127
  %27 = add nsw i32 %26, %18
  %28 = add nsw i32 %27, %25
  %29 = fadd float %24, -1.000000e+00
  %30 = add i32 %17, 15
  %31 = and i32 %30, 8388592
  %32 = icmp eq i32 %31, 0
  br i1 %32, label %33, label %57

33:                                               ; preds = %13
  %34 = fcmp oeq float %29, 0.000000e+00
  br i1 %34, label %35, label %42

35:                                               ; preds = %33
  %36 = icmp eq i32 %28, 0
  br i1 %36, label %112, label %37

37:                                               ; preds = %35
  %38 = sitofp i32 %28 to float
  %39 = fmul nnan float %38, f0x3F317180
  %40 = fmul nnan float %38, f0x3717F7D1
  %41 = fadd float %39, %40
  br label %112

42:                                               ; preds = %33
  %43 = fmul float %29, %29
  %44 = fmul float %29, f0x3EAAAAAB
  %45 = fsub float 5.000000e-01, %44
  %46 = fmul float %43, %45
  %47 = icmp eq i32 %28, 0
  br i1 %47, label %48, label %50

48:                                               ; preds = %42
  %49 = fsub float %29, %46
  br label %112

50:                                               ; preds = %42
  %51 = sitofp i32 %28 to float
  %52 = fmul nnan float %51, f0x3F317180
  %53 = fmul nnan float %51, f0x3717F7D1
  %54 = fsub float %46, %53
  %55 = fsub float %54, %29
  %56 = fsub float %52, %55
  br label %112

57:                                               ; preds = %13
  %58 = fadd float %29, 2.000000e+00
  %59 = fdiv float %29, %58
  %60 = sitofp i32 %28 to float
  %61 = fmul float %59, %59
  %62 = add nsw i32 %19, -3187664
  %63 = fmul float %61, %61
  %64 = sub nsw i32 3523208, %19
  %65 = fmul float %63, f0x3E1CD04F
  %66 = fadd float %65, f0x3E638E29
  %67 = fmul float %63, %66
  %68 = fadd float %67, 4.000000e-01
  %69 = fmul float %63, %68
  %70 = fmul float %63, f0x3E178897
  %71 = fadd float %70, f0x3E3A3325
  %72 = fmul float %63, %71
  %73 = fadd float %72, f0x3E924925
  %74 = fmul float %63, %73
  %75 = fadd float %74, f0x3F2AAAAB
  %76 = fmul float %61, %75
  %77 = or i32 %62, %64
  %78 = fadd float %69, %76
  %79 = icmp sgt i32 %77, 0
  br i1 %79, label %80, label %98

80:                                               ; preds = %57
  %81 = fmul float %29, 5.000000e-01
  %82 = fmul float %29, %81
  %83 = icmp eq i32 %28, 0
  br i1 %83, label %84, label %89

84:                                               ; preds = %80
  %85 = fadd float %82, %78
  %86 = fmul float %59, %85
  %87 = fsub float %86, %82
  %88 = fadd float %29, %87
  br label %112

89:                                               ; preds = %80
  %90 = fmul nnan float %60, f0x3F317180
  %91 = fadd float %82, %78
  %92 = fmul float %59, %91
  %93 = fmul nnan float %60, f0x3717F7D1
  %94 = fadd float %93, %92
  %95 = fsub float %82, %94
  %96 = fsub float %95, %29
  %97 = fsub float %90, %96
  br label %112

98:                                               ; preds = %57
  %99 = icmp eq i32 %28, 0
  br i1 %99, label %100, label %104

100:                                              ; preds = %98
  %101 = fsub float %29, %78
  %102 = fmul float %59, %101
  %103 = fsub float %29, %102
  br label %112

104:                                              ; preds = %98
  %105 = fmul nnan float %60, f0x3F317180
  %106 = fsub float %29, %78
  %107 = fmul float %59, %106
  %108 = fmul nnan float %60, f0x3717F7D1
  %109 = fsub float %107, %108
  %110 = fsub float %109, %29
  %111 = fsub float %105, %110
  br label %112

112:                                              ; preds = %35, %1, %104, %100, %89, %84, %50, %48, %37, %11, %6
  %113 = phi float [ %12, %11 ], [ %8, %6 ], [ -inf, %1 ], [ %41, %37 ], [ %49, %48 ], [ %56, %50 ], [ %88, %84 ], [ %97, %89 ], [ %103, %100 ], [ %111, %104 ], [ 0.000000e+00, %35 ]
  ret float %113
}

; Function Attrs: nounwind
define dso_local float @__ieee754_log10f(float noundef %0) local_unnamed_addr #2 {
  %2 = bitcast float %0 to i32
  %3 = fcmp oeq float %0, 0.000000e+00
  br i1 %3, label %35, label %4

4:                                                ; preds = %1
  %5 = icmp slt i32 %2, 0
  br i1 %5, label %6, label %9

6:                                                ; preds = %4
  %7 = fsub float %0, %0
  %8 = fdiv float %7, 0.000000e+00
  br label %35

9:                                                ; preds = %4
  %10 = icmp samesign ult i32 %2, 2139095040
  br i1 %10, label %13, label %11

11:                                               ; preds = %9
  %12 = fadd float %0, %0
  br label %35

13:                                               ; preds = %9
  %14 = icmp samesign ult i32 %2, 8388608
  %15 = fmul float %0, f0x4C000000
  %16 = bitcast float %15 to i32
  %17 = select i1 %14, i32 %16, i32 %2
  %18 = ashr i32 %17, 23
  %19 = select i1 %14, i32 -152, i32 -127
  %20 = add nsw i32 %19, %18
  %21 = lshr i32 %20, 31
  %22 = and i32 %17, 8388607
  %23 = shl nuw nsw i32 %21, 23
  %24 = or disjoint i32 %23, %22
  %25 = xor i32 %24, 1065353216
  %26 = add nsw i32 %21, %20
  %27 = sitofp i32 %26 to float
  %28 = bitcast i32 %25 to float
  %29 = fmul nnan float %27, f0x355427DB
  %30 = tail call float @__ieee754_logf(float noundef %28) #5
  %31 = fmul float %30, f0x3EDE5BD9
  %32 = fadd float %29, %31
  %33 = fmul nnan float %27, f0x3E9A2080
  %34 = fadd float %33, %32
  br label %35

35:                                               ; preds = %1, %13, %11, %6
  %36 = phi float [ %12, %11 ], [ %8, %6 ], [ %34, %13 ], [ -inf, %1 ]
  ret float %36
}

; Function Attrs: nounwind
define dso_local float @__ieee754_powf(float noundef %0, float noundef %1) local_unnamed_addr #2 {
  %3 = bitcast float %0 to i32
  %4 = bitcast float %1 to i32
  %5 = tail call float @llvm.fabs.f32(float %0)
  %6 = bitcast float %5 to i32
  %7 = tail call float @llvm.fabs.f32(float %1)
  %8 = bitcast float %7 to i32
  %9 = icmp eq i32 %8, 0
  br i1 %9, label %10, label %18

10:                                               ; preds = %2
  %11 = and i32 %3, 2143289344
  %12 = icmp ne i32 %11, 2139095040
  %13 = and i32 %3, 4194303
  %14 = icmp eq i32 %13, 0
  %15 = or i1 %12, %14
  br i1 %15, label %340, label %16

16:                                               ; preds = %10
  %17 = fadd float %0, %1
  br label %340

18:                                               ; preds = %2
  %19 = icmp samesign ugt i32 %6, 2139095040
  %20 = icmp samesign ugt i32 %8, 2139095040
  %21 = select i1 %19, i1 true, i1 %20
  br i1 %21, label %22, label %32

22:                                               ; preds = %18
  %23 = icmp eq i32 %3, 1065353216
  br i1 %23, label %24, label %30

24:                                               ; preds = %22
  %25 = and i32 %4, 2143289344
  %26 = icmp ne i32 %25, 2139095040
  %27 = and i32 %4, 4194303
  %28 = icmp eq i32 %27, 0
  %29 = or i1 %26, %28
  br i1 %29, label %340, label %30

30:                                               ; preds = %24, %22
  %31 = fadd float %0, %1
  br label %340

32:                                               ; preds = %18
  %33 = icmp slt i32 %3, 0
  br i1 %33, label %34, label %47

34:                                               ; preds = %32
  %35 = icmp samesign ugt i32 %8, 1266679807
  br i1 %35, label %47, label %36

36:                                               ; preds = %34
  %37 = icmp samesign ugt i32 %8, 1065353215
  br i1 %37, label %38, label %47

38:                                               ; preds = %36
  %39 = lshr i32 %8, 23
  %40 = sub nuw nsw i32 150, %39
  %41 = lshr i32 %8, %40
  %42 = shl i32 %41, %40
  %43 = icmp eq i32 %42, %8
  br i1 %43, label %44, label %47

44:                                               ; preds = %38
  %45 = and i32 %41, 1
  %46 = sub nuw nsw i32 2, %45
  br label %47

47:                                               ; preds = %34, %38, %44, %36, %32
  %48 = phi i32 [ 0, %32 ], [ %46, %44 ], [ 0, %38 ], [ 0, %36 ], [ 2, %34 ]
  switch i32 %8, label %64 [
    i32 2139095040, label %49
    i32 1065353216, label %60
  ]

49:                                               ; preds = %47
  %50 = icmp eq i32 %6, 1065353216
  br i1 %50, label %340, label %51

51:                                               ; preds = %49
  %52 = icmp samesign ugt i32 %6, 1065353216
  br i1 %52, label %53, label %56

53:                                               ; preds = %51
  %54 = icmp sgt i32 %4, -1
  %55 = select i1 %54, float %1, float 0.000000e+00
  br label %340

56:                                               ; preds = %51
  %57 = icmp slt i32 %4, 0
  %58 = fneg float %1
  %59 = select i1 %57, float %58, float 0.000000e+00
  br label %340

60:                                               ; preds = %47
  %61 = icmp slt i32 %4, 0
  br i1 %61, label %62, label %340

62:                                               ; preds = %60
  %63 = fdiv float 1.000000e+00, %0
  br label %340

64:                                               ; preds = %47
  %65 = icmp eq i32 %4, 1073741824
  br i1 %65, label %66, label %68

66:                                               ; preds = %64
  %67 = fmul float %0, %0
  br label %340

68:                                               ; preds = %64
  %69 = icmp eq i32 %4, 1056964608
  %70 = icmp sgt i32 %3, -1
  %71 = and i1 %70, %69
  br i1 %71, label %72, label %74

72:                                               ; preds = %68
  %73 = tail call float @llvm.sqrt.f32(float %0)
  br label %340

74:                                               ; preds = %68
  %75 = icmp eq i32 %6, 0
  %76 = and i32 %6, 1073741823
  %77 = icmp eq i32 %76, 1065353216
  %78 = or i1 %75, %77
  br i1 %78, label %79, label %94

79:                                               ; preds = %74
  %80 = icmp slt i32 %4, 0
  %81 = fdiv float 1.000000e+00, %5
  %82 = select i1 %80, float %81, float %5
  br i1 %33, label %83, label %340

83:                                               ; preds = %79
  %84 = add nsw i32 %6, -1065353216
  %85 = or disjoint i32 %48, %84
  %86 = icmp eq i32 %85, 0
  br i1 %86, label %87, label %90

87:                                               ; preds = %83
  %88 = fsub float %82, %82
  %89 = fdiv float %88, %88
  br label %340

90:                                               ; preds = %83
  %91 = icmp eq i32 %48, 1
  br i1 %91, label %92, label %340

92:                                               ; preds = %90
  %93 = fneg float %82
  br label %340

94:                                               ; preds = %74
  %95 = lshr i32 %3, 31
  %96 = add nsw i32 %95, -1
  %97 = or i32 %48, %96
  %98 = icmp eq i32 %97, 0
  br i1 %98, label %99, label %102

99:                                               ; preds = %94
  %100 = fsub float %0, %0
  %101 = fdiv float %100, %100
  br label %340

102:                                              ; preds = %94
  %103 = icmp samesign ugt i32 %8, 1291845632
  br i1 %103, label %104, label %131

104:                                              ; preds = %102
  %105 = icmp samesign ult i32 %6, 1065353204
  br i1 %105, label %106, label %108

106:                                              ; preds = %104
  %107 = icmp slt i32 %4, 0
  br i1 %107, label %340, label %112

108:                                              ; preds = %104
  %109 = icmp samesign ugt i32 %6, 1065353223
  br i1 %109, label %110, label %113

110:                                              ; preds = %108
  %111 = icmp sgt i32 %4, 0
  br i1 %111, label %340, label %112

112:                                              ; preds = %106, %110
  br label %340

113:                                              ; preds = %108
  %114 = fadd float %5, -1.000000e+00
  %115 = fmul float %114, %114
  %116 = fmul float %114, 2.500000e-01
  %117 = fsub float f0x3EAAAAAB, %116
  %118 = fmul float %114, %117
  %119 = fsub float 5.000000e-01, %118
  %120 = fmul float %115, %119
  %121 = fmul float %114, f0x3FB8AA00
  %122 = fmul float %114, f0x36ECA570
  %123 = fmul float %120, f0x3FB8AA3B
  %124 = fsub float %122, %123
  %125 = fadd float %121, %124
  %126 = bitcast float %125 to i32
  %127 = and i32 %126, -4096
  %128 = bitcast i32 %127 to float
  %129 = fsub float %128, %121
  %130 = fsub float %124, %129
  br label %230

131:                                              ; preds = %102
  %132 = icmp samesign ult i32 %6, 8388608
  %133 = fmul float %5, f0x4B800000
  %134 = bitcast float %133 to i32
  %135 = select i1 %132, i32 %134, i32 %6
  %136 = ashr i32 %135, 23
  %137 = select i1 %132, i32 -151, i32 -127
  %138 = add nsw i32 %137, %136
  %139 = and i32 %135, 8388607
  %140 = or disjoint i32 %139, 1065353216
  %141 = icmp samesign ult i32 %139, 1885298
  br i1 %141, label %147, label %142

142:                                              ; preds = %131
  %143 = icmp samesign ult i32 %139, 6140887
  br i1 %143, label %147, label %144

144:                                              ; preds = %142
  %145 = add nsw i32 %138, 1
  %146 = or disjoint i32 %139, 1056964608
  br label %147

147:                                              ; preds = %142, %131, %144
  %148 = phi i32 [ %146, %144 ], [ %140, %131 ], [ %140, %142 ]
  %149 = phi i32 [ %145, %144 ], [ %138, %131 ], [ %138, %142 ]
  %150 = phi i32 [ 0, %144 ], [ 0, %131 ], [ 1, %142 ]
  %151 = bitcast i32 %148 to float
  %152 = zext nneg i32 %150 to i64
  %153 = getelementptr inbounds nuw [4 x i8], ptr @bp.12, i64 %152
  %154 = load float, ptr %153, align 4, !tbaa !12
  %155 = fsub float %151, %154
  %156 = fadd float %154, %151
  %157 = fdiv float 1.000000e+00, %156
  %158 = fmul float %155, %157
  %159 = bitcast float %158 to i32
  %160 = and i32 %159, -4096
  %161 = bitcast i32 %160 to float
  %162 = lshr i32 %148, 1
  %163 = and i32 %162, 1610608640
  %164 = add nuw nsw i32 %163, 541065216
  %165 = shl nuw nsw i32 %150, 21
  %166 = add nuw nsw i32 %164, %165
  %167 = bitcast i32 %166 to float
  %168 = fsub float %154, %167
  %169 = fadd float %168, %151
  %170 = fmul float %167, %161
  %171 = fsub float %155, %170
  %172 = fmul float %169, %161
  %173 = fsub float %171, %172
  %174 = fmul float %157, %173
  %175 = fmul float %158, %158
  %176 = fmul float %175, %175
  %177 = fmul float %175, f0x3E53F142
  %178 = fadd float %177, f0x3E6C3255
  %179 = fmul float %175, %178
  %180 = fadd float %179, f0x3E8BA305
  %181 = fmul float %175, %180
  %182 = fadd float %181, f0x3EAAAAAB
  %183 = fmul float %175, %182
  %184 = fadd float %183, f0x3EDB6DB7
  %185 = fmul float %175, %184
  %186 = fadd float %185, 6.000000e-01
  %187 = fmul float %176, %186
  %188 = fadd float %158, %161
  %189 = fmul float %188, %174
  %190 = fadd float %189, %187
  %191 = fmul float %161, %161
  %192 = fadd float %191, 3.000000e+00
  %193 = fadd float %192, %190
  %194 = bitcast float %193 to i32
  %195 = and i32 %194, -4096
  %196 = bitcast i32 %195 to float
  %197 = fadd float %196, -3.000000e+00
  %198 = fsub float %197, %191
  %199 = fsub float %190, %198
  %200 = fmul float %161, %196
  %201 = fmul float %174, %196
  %202 = fmul float %158, %199
  %203 = fadd float %201, %202
  %204 = fadd float %200, %203
  %205 = bitcast float %204 to i32
  %206 = and i32 %205, -4096
  %207 = bitcast i32 %206 to float
  %208 = fsub float %207, %200
  %209 = fsub float %203, %208
  %210 = fmul float %207, f0x3F764000
  %211 = fmul float %207, f0x38F623C6
  %212 = fmul float %209, f0x3F76384F
  %213 = fsub float %212, %211
  %214 = getelementptr inbounds nuw [4 x i8], ptr @dp_l.13, i64 %152
  %215 = load float, ptr %214, align 4, !tbaa !12
  %216 = fadd float %215, %213
  %217 = sitofp i32 %149 to float
  %218 = fadd float %210, %216
  %219 = getelementptr inbounds nuw [4 x i8], ptr @dp_h.14, i64 %152
  %220 = load float, ptr %219, align 4, !tbaa !12
  %221 = fadd float %220, %218
  %222 = fadd float %221, %217
  %223 = bitcast float %222 to i32
  %224 = and i32 %223, -4096
  %225 = bitcast i32 %224 to float
  %226 = fsub float %225, %217
  %227 = fsub float %226, %220
  %228 = fsub float %227, %210
  %229 = fsub float %216, %228
  br label %230

230:                                              ; preds = %147, %113
  %231 = phi float [ %130, %113 ], [ %229, %147 ]
  %232 = phi float [ %128, %113 ], [ %225, %147 ]
  %233 = add nsw i32 %48, -1
  %234 = or i32 %233, %96
  %235 = icmp eq i32 %234, 0
  %236 = and i32 %4, -4096
  %237 = bitcast i32 %236 to float
  %238 = fsub float %1, %237
  %239 = fmul float %238, %232
  %240 = fmul float %1, %231
  %241 = fadd float %240, %239
  %242 = fmul float %232, %237
  %243 = fadd float %242, %241
  %244 = bitcast float %243 to i32
  %245 = tail call float @llvm.fabs.f32(float %243)
  %246 = bitcast float %245 to i32
  %247 = icmp sgt i32 %244, 0
  br i1 %247, label %248, label %260

248:                                              ; preds = %230
  %249 = icmp samesign ugt i32 %246, 1124073472
  br i1 %249, label %250, label %252

250:                                              ; preds = %248
  %251 = select i1 %235, float -inf, float +inf
  br label %340

252:                                              ; preds = %248
  %253 = icmp eq i32 %246, 1124073472
  br i1 %253, label %254, label %271

254:                                              ; preds = %252
  %255 = fadd float %241, f0x3338AA3C
  %256 = fsub float %243, %242
  %257 = fcmp ogt float %255, %256
  br i1 %257, label %258, label %273

258:                                              ; preds = %254
  %259 = select i1 %235, float -inf, float +inf
  br label %340

260:                                              ; preds = %230
  %261 = icmp samesign ugt i32 %246, 1125515264
  br i1 %261, label %262, label %264

262:                                              ; preds = %260
  %263 = select i1 %235, float -0.000000e+00, float 0.000000e+00
  br label %340

264:                                              ; preds = %260
  %265 = icmp ne i32 %246, 1125515264
  %266 = fsub float %243, %242
  %267 = fcmp ugt float %241, %266
  %268 = or i1 %267, %265
  br i1 %268, label %271, label %269

269:                                              ; preds = %264
  %270 = select i1 %235, float -0.000000e+00, float 0.000000e+00
  br label %340

271:                                              ; preds = %264, %252
  %272 = icmp samesign ugt i32 %246, 1056964608
  br i1 %272, label %273, label %294

273:                                              ; preds = %254, %271
  %274 = lshr i32 %246, 23
  %275 = add nsw i32 %274, -126
  %276 = lshr i32 8388608, %275
  %277 = add nsw i32 %276, %244
  %278 = lshr i32 %277, 23
  %279 = and i32 %278, 255
  %280 = add nsw i32 %279, -127
  %281 = ashr i32 -8388608, %280
  %282 = and i32 %281, %277
  %283 = bitcast i32 %282 to float
  %284 = and i32 %277, 8388607
  %285 = or disjoint i32 %284, 8388608
  %286 = sub nsw i32 150, %279
  %287 = lshr i32 %285, %286
  %288 = icmp slt i32 %244, 0
  %289 = sub nsw i32 0, %287
  %290 = select i1 %288, i32 %289, i32 %287
  %291 = fsub float %242, %283
  %292 = fadd float %241, %291
  %293 = bitcast float %292 to i32
  br label %294

294:                                              ; preds = %273, %271
  %295 = phi i32 [ %293, %273 ], [ %244, %271 ]
  %296 = phi i32 [ %290, %273 ], [ 0, %271 ]
  %297 = phi float [ %291, %273 ], [ %242, %271 ]
  %298 = and i32 %295, -32768
  %299 = bitcast i32 %298 to float
  %300 = fmul float %299, f0x3F317200
  %301 = fsub float %299, %297
  %302 = fsub float %241, %301
  %303 = fmul float %302, f0x3F317218
  %304 = fmul float %299, f0x35BFBE8C
  %305 = fadd float %304, %303
  %306 = fadd float %300, %305
  %307 = fsub float %306, %300
  %308 = fsub float %305, %307
  %309 = fmul float %306, %306
  %310 = fmul float %309, f0x3331BB4C
  %311 = fadd float %310, f0xB5DDEA0E
  %312 = fmul float %309, %311
  %313 = fadd float %312, f0x388AB355
  %314 = fmul float %309, %313
  %315 = fadd float %314, f0xBB360B61
  %316 = fmul float %309, %315
  %317 = fadd float %316, f0x3E2AAAAB
  %318 = fmul float %309, %317
  %319 = fsub float %306, %318
  %320 = fmul float %306, %319
  %321 = fadd float %319, -2.000000e+00
  %322 = fdiv float %320, %321
  %323 = fmul float %306, %308
  %324 = fadd float %308, %323
  %325 = fsub float %322, %324
  %326 = fsub float %306, %325
  %327 = fadd float %326, 1.000000e+00
  %328 = bitcast float %327 to i32
  %329 = shl i32 %296, 23
  %330 = add nsw i32 %329, %328
  %331 = icmp slt i32 %330, 8388608
  br i1 %331, label %332, label %334

332:                                              ; preds = %294
  %333 = tail call float @scalbnf(float noundef %327, i32 noundef %296) #5
  br label %336

334:                                              ; preds = %294
  %335 = bitcast i32 %330 to float
  br label %336

336:                                              ; preds = %334, %332
  %337 = phi float [ %333, %332 ], [ %335, %334 ]
  %338 = fneg float %337
  %339 = select i1 %235, float %338, float %337
  br label %340

340:                                              ; preds = %110, %106, %112, %79, %90, %92, %87, %60, %49, %24, %10, %336, %269, %262, %258, %250, %99, %72, %66, %62, %56, %53, %30, %16
  %341 = phi float [ %17, %16 ], [ %270, %269 ], [ %31, %30 ], [ 1.000000e+00, %10 ], [ 1.000000e+00, %24 ], [ %55, %53 ], [ %59, %56 ], [ %63, %62 ], [ 1.000000e+00, %49 ], [ %67, %66 ], [ %73, %72 ], [ %0, %60 ], [ %101, %99 ], [ %82, %79 ], [ +inf, %110 ], [ %251, %250 ], [ %259, %258 ], [ %339, %336 ], [ %263, %262 ], [ %89, %87 ], [ %93, %92 ], [ %82, %90 ], [ 0.000000e+00, %112 ], [ +inf, %106 ]
  ret float %341
}

; Function Attrs: nounwind
define dso_local i32 @__ieee754_rem_pio2f(float noundef %0, ptr noundef %1) local_unnamed_addr #2 {
  %3 = alloca [3 x float], align 4
  call void @llvm.lifetime.start.p0(ptr nonnull %3) #6
  %4 = bitcast float %0 to i32
  %5 = tail call float @llvm.fabs.f32(float %0)
  %6 = bitcast float %5 to i32
  %7 = icmp samesign ult i32 %6, 1061752793
  br i1 %7, label %8, label %10

8:                                                ; preds = %2
  store float %0, ptr %1, align 4, !tbaa !12
  %9 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float 0.000000e+00, ptr %9, align 4, !tbaa !12
  br label %146

10:                                               ; preds = %2
  %11 = icmp samesign ult i32 %6, 1075235812
  br i1 %11, label %12, label %42

12:                                               ; preds = %10
  %13 = icmp sgt i32 %4, 0
  %14 = and i32 %6, 2147483632
  %15 = icmp eq i32 %14, 1070141392
  br i1 %13, label %16, label %29

16:                                               ; preds = %12
  %17 = fadd float %0, f0xBFC90F80
  br i1 %15, label %23, label %18

18:                                               ; preds = %16
  %19 = fadd float %17, f0xB7354443
  store float %19, ptr %1, align 4, !tbaa !12
  %20 = fsub float %17, %19
  %21 = fadd float %20, f0xB7354443
  %22 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %21, ptr %22, align 4, !tbaa !12
  br label %146

23:                                               ; preds = %16
  %24 = fadd float %17, f0xB7354400
  %25 = fadd float %24, -6.077100e-11
  store float %25, ptr %1, align 4, !tbaa !12
  %26 = fsub float %24, %25
  %27 = fadd float %26, -6.077100e-11
  %28 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %27, ptr %28, align 4, !tbaa !12
  br label %146

29:                                               ; preds = %12
  %30 = fadd float %0, f0x3FC90F80
  br i1 %15, label %36, label %31

31:                                               ; preds = %29
  %32 = fadd float %30, f0x37354443
  store float %32, ptr %1, align 4, !tbaa !12
  %33 = fsub float %30, %32
  %34 = fadd float %33, f0x37354443
  %35 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %34, ptr %35, align 4, !tbaa !12
  br label %146

36:                                               ; preds = %29
  %37 = fadd float %30, f0x37354400
  %38 = fadd float %37, 6.077100e-11
  store float %38, ptr %1, align 4, !tbaa !12
  %39 = fsub float %37, %38
  %40 = fadd float %39, 6.077100e-11
  %41 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %40, ptr %41, align 4, !tbaa !12
  br label %146

42:                                               ; preds = %10
  %43 = icmp samesign ult i32 %6, 1128861569
  br i1 %43, label %44, label %107

44:                                               ; preds = %42
  %45 = fmul float %5, f0x3F22F984
  %46 = fadd float %45, 5.000000e-01
  %47 = fptosi float %46 to i32
  %48 = sitofp i32 %47 to float
  %49 = fmul nnan float %48, f0x3FC90F80
  %50 = fsub float %5, %49
  %51 = fmul nnan float %48, f0x37354443
  %52 = icmp slt i32 %47, 32
  br i1 %52, label %53, label %62

53:                                               ; preds = %44
  %54 = and i32 %6, 2147483392
  %55 = sext i32 %47 to i64
  %56 = getelementptr [4 x i8], ptr @npio2_hw.15, i64 %55
  %57 = getelementptr i8, ptr %56, i64 -4
  %58 = load i32, ptr %57, align 4, !tbaa !9
  %59 = icmp eq i32 %54, %58
  br i1 %59, label %62, label %60

60:                                               ; preds = %53
  %61 = fsub float %50, %51
  br label %91

62:                                               ; preds = %53, %44
  %63 = lshr i32 %6, 23
  %64 = fsub float %50, %51
  store float %64, ptr %1, align 4, !tbaa !12
  %65 = bitcast float %64 to i32
  %66 = lshr i32 %65, 23
  %67 = and i32 %66, 255
  %68 = sub nsw i32 %63, %67
  %69 = icmp sgt i32 %68, 8
  br i1 %69, label %70, label %95

70:                                               ; preds = %62
  %71 = fmul nnan float %48, f0x37354400
  %72 = fsub float %50, %71
  %73 = fmul nnan float %48, 6.077100e-11
  %74 = fsub float %50, %72
  %75 = fsub float %74, %71
  %76 = fsub float %73, %75
  %77 = fsub float %72, %76
  store float %77, ptr %1, align 4, !tbaa !12
  %78 = bitcast float %77 to i32
  %79 = lshr i32 %78, 23
  %80 = and i32 %79, 255
  %81 = sub nsw i32 %63, %80
  %82 = icmp sgt i32 %81, 25
  br i1 %82, label %83, label %95

83:                                               ; preds = %70
  %84 = fmul nnan float %48, f0x2E85A300
  %85 = fsub float %72, %84
  %86 = fmul nnan float %48, f0x248D3132
  %87 = fsub float %72, %85
  %88 = fsub float %87, %84
  %89 = fsub float %86, %88
  %90 = fsub float %85, %89
  br label %91

91:                                               ; preds = %60, %83
  %92 = phi float [ %90, %83 ], [ %61, %60 ]
  %93 = phi float [ %85, %83 ], [ %50, %60 ]
  %94 = phi float [ %89, %83 ], [ %51, %60 ]
  store float %92, ptr %1, align 4, !tbaa !12
  br label %95

95:                                               ; preds = %91, %62, %70
  %96 = phi float [ %77, %70 ], [ %64, %62 ], [ %92, %91 ]
  %97 = phi float [ %72, %70 ], [ %50, %62 ], [ %93, %91 ]
  %98 = phi float [ %76, %70 ], [ %51, %62 ], [ %94, %91 ]
  %99 = fsub float %97, %96
  %100 = fsub float %99, %98
  %101 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %100, ptr %101, align 4, !tbaa !12
  %102 = icmp slt i32 %4, 0
  br i1 %102, label %103, label %146

103:                                              ; preds = %95
  %104 = fneg float %96
  store float %104, ptr %1, align 4, !tbaa !12
  %105 = fneg float %100
  store float %105, ptr %101, align 4, !tbaa !12
  %106 = sub nsw i32 0, %47
  br label %146

107:                                              ; preds = %42
  %108 = icmp samesign ult i32 %6, 2139095040
  br i1 %108, label %112, label %109

109:                                              ; preds = %107
  %110 = fsub float %0, %0
  %111 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %110, ptr %111, align 4, !tbaa !12
  store float %110, ptr %1, align 4, !tbaa !12
  br label %146

112:                                              ; preds = %107
  %113 = lshr i32 %6, 23
  %114 = add nsw i32 %113, -134
  %115 = shl nuw nsw i32 %114, 23
  %116 = sub nuw nsw i32 %6, %115
  %117 = bitcast i32 %116 to float
  %118 = fptosi float %117 to i32
  %119 = sitofp i32 %118 to float
  store float %119, ptr %3, align 4, !tbaa !12
  %120 = fsub float %117, %119
  %121 = fmul float %120, 2.560000e+02
  %122 = fptosi float %121 to i32
  %123 = sitofp i32 %122 to float
  %124 = getelementptr inbounds nuw i8, ptr %3, i64 4
  store float %123, ptr %124, align 4, !tbaa !12
  %125 = fsub float %121, %123
  %126 = fmul float %125, 2.560000e+02
  %127 = getelementptr inbounds nuw i8, ptr %3, i64 8
  store float %126, ptr %127, align 4, !tbaa !12
  br label %128

128:                                              ; preds = %128, %112
  %129 = phi i64 [ %134, %128 ], [ 3, %112 ]
  %130 = getelementptr [4 x i8], ptr %3, i64 %129
  %131 = getelementptr i8, ptr %130, i64 -4
  %132 = load float, ptr %131, align 4, !tbaa !12
  %133 = fcmp oeq float %132, 0.000000e+00
  %134 = add nsw i64 %129, -1
  br i1 %133, label %128, label %135, !llvm.loop !14

135:                                              ; preds = %128
  %136 = trunc nsw i64 %129 to i32
  %137 = call i32 @__kernel_rem_pio2f(ptr noundef nonnull %3, ptr noundef %1, i32 noundef %114, i32 noundef %136, i32 noundef 2, ptr noundef nonnull @two_over_pi.16) #5
  %138 = icmp slt i32 %4, 0
  br i1 %138, label %139, label %146

139:                                              ; preds = %135
  %140 = load float, ptr %1, align 4, !tbaa !12
  %141 = fneg float %140
  store float %141, ptr %1, align 4, !tbaa !12
  %142 = getelementptr inbounds nuw i8, ptr %1, i64 4
  %143 = load float, ptr %142, align 4, !tbaa !12
  %144 = fneg float %143
  store float %144, ptr %142, align 4, !tbaa !12
  %145 = sub nsw i32 0, %137
  br label %146

146:                                              ; preds = %135, %95, %31, %36, %18, %23, %139, %109, %103, %8
  %147 = phi i32 [ 0, %8 ], [ 0, %109 ], [ 1, %18 ], [ %106, %103 ], [ -1, %31 ], [ %145, %139 ], [ %47, %95 ], [ 1, %23 ], [ -1, %36 ], [ %137, %135 ]
  call void @llvm.lifetime.end.p0(ptr nonnull %3) #6
  ret i32 %147
}

; Function Attrs: nounwind
define dso_local float @__ieee754_sinhf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @llvm.fabs.f32(float %0)
  %3 = bitcast float %2 to i32
  %4 = icmp samesign ult i32 %3, 2139095040
  br i1 %4, label %7, label %5

5:                                                ; preds = %1
  %6 = fadd float %0, %0
  br label %44

7:                                                ; preds = %1
  %8 = tail call float @llvm.copysign.f32(float 5.000000e-01, float %0)
  %9 = icmp samesign ult i32 %3, 1102053376
  br i1 %9, label %10, label %30

10:                                               ; preds = %7
  %11 = icmp samesign ult i32 %3, 830472192
  %12 = fadd float %0, f0x7CF0BDC2
  %13 = fcmp ogt float %12, 1.000000e+00
  %14 = and i1 %13, %11
  br i1 %14, label %44, label %15

15:                                               ; preds = %10
  %16 = tail call float @expm1f(float noundef %2) #5
  %17 = icmp samesign ult i32 %3, 1065353216
  br i1 %17, label %18, label %25

18:                                               ; preds = %15
  %19 = fmul float %16, 2.000000e+00
  %20 = fmul float %16, %16
  %21 = fadd float %16, 1.000000e+00
  %22 = fdiv float %20, %21
  %23 = fsub float %19, %22
  %24 = fmul float %8, %23
  br label %44

25:                                               ; preds = %15
  %26 = fadd float %16, 1.000000e+00
  %27 = fdiv float %16, %26
  %28 = fadd float %16, %27
  %29 = fmul float %8, %28
  br label %44

30:                                               ; preds = %7
  %31 = icmp samesign ult i32 %3, 1118925336
  br i1 %31, label %32, label %35

32:                                               ; preds = %30
  %33 = tail call float @__ieee754_expf(float noundef %2) #5
  %34 = fmul float %8, %33
  br label %44

35:                                               ; preds = %30
  %36 = icmp samesign ult i32 %3, 1119016189
  br i1 %36, label %37, label %42

37:                                               ; preds = %35
  %38 = fmul float %2, 5.000000e-01
  %39 = tail call float @__ieee754_expf(float noundef %38) #5
  %40 = fmul float %8, %39
  %41 = fmul float %39, %40
  br label %44

42:                                               ; preds = %35
  %43 = fmul float %0, f0x7CF0BDC2
  br label %44

44:                                               ; preds = %10, %42, %37, %32, %25, %18, %5
  %45 = phi float [ %6, %5 ], [ %24, %18 ], [ %29, %25 ], [ %34, %32 ], [ %41, %37 ], [ %43, %42 ], [ %0, %10 ]
  ret float %45
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @__kernel_cos(double noundef %0, double noundef %1) local_unnamed_addr #0 {
  %3 = bitcast double %0 to i64
  %4 = lshr i64 %3, 32
  %5 = trunc nuw i64 %4 to i32
  %6 = and i32 %5, 2147483647
  %7 = icmp samesign ult i32 %6, 1044381696
  %8 = fptosi double %0 to i32
  %9 = icmp eq i32 %8, 0
  %10 = select i1 %7, i1 %9, i1 false
  br i1 %10, label %47, label %11

11:                                               ; preds = %2
  %12 = fmul double %0, %0
  %13 = fmul double %12, f0x3DA8FAE9BE8838D4
  %14 = fsub double f0x3E21EE9EBDB4B1C4, %13
  %15 = fmul double %12, %14
  %16 = fadd double %15, f0xBE927E4F809C52AD
  %17 = fmul double %12, %16
  %18 = fadd double %17, f0x3EFA01A019CB1590
  %19 = fmul double %12, %18
  %20 = fadd double %19, f0xBF56C16C16C15177
  %21 = fmul double %12, %20
  %22 = fadd double %21, f0x3FA555555555554C
  %23 = fmul double %12, %22
  %24 = icmp samesign ult i32 %6, 1070805811
  br i1 %24, label %25, label %32

25:                                               ; preds = %11
  %26 = fmul double %12, 5.000000e-01
  %27 = fmul double %12, %23
  %28 = fmul double %0, %1
  %29 = fsub double %28, %27
  %30 = fadd double %26, %29
  %31 = fsub double 1.000000e+00, %30
  br label %47

32:                                               ; preds = %11
  %33 = icmp samesign ugt i32 %6, 1072234496
  %34 = add nsw i32 %6, -2097152
  %35 = zext nneg i32 %34 to i64
  %36 = shl nuw nsw i64 %35, 32
  %37 = bitcast i64 %36 to double
  %38 = select i1 %33, double 2.812500e-01, double %37
  %39 = fmul double %12, 5.000000e-01
  %40 = fsub double %39, %38
  %41 = fsub double 1.000000e+00, %38
  %42 = fmul double %12, %23
  %43 = fmul double %0, %1
  %44 = fsub double %43, %42
  %45 = fadd double %40, %44
  %46 = fsub double %41, %45
  br label %47

47:                                               ; preds = %2, %32, %25
  %48 = phi double [ %46, %32 ], [ %31, %25 ], [ 1.000000e+00, %2 ]
  ret double %48
}

; Function Attrs: nounwind
define dso_local range(i32 0, 8) i32 @__kernel_rem_pio2(ptr nofree noundef readonly captures(none) %0, ptr nofree noundef writeonly captures(none) %1, i32 noundef %2, i32 noundef %3, i32 noundef %4, ptr nofree noundef readonly captures(none) %5) local_unnamed_addr #2 {
  %7 = alloca [20 x i32], align 16
  %8 = alloca [20 x double], align 16
  %9 = alloca [20 x double], align 16
  %10 = alloca [20 x double], align 16
  call void @llvm.lifetime.start.p0(ptr nonnull %7) #6
  call void @llvm.lifetime.start.p0(ptr nonnull %8) #6
  call void @llvm.lifetime.start.p0(ptr nonnull %9) #6
  call void @llvm.lifetime.start.p0(ptr nonnull %10) #6
  %11 = sext i32 %4 to i64
  %12 = getelementptr inbounds [4 x i8], ptr @init_jk, i64 %11
  %13 = load i32, ptr %12, align 4, !tbaa !9
  %14 = add nsw i32 %3, -1
  %15 = add nsw i32 %2, -3
  %16 = sdiv i32 %15, 24
  %17 = tail call i32 @llvm.smax.i32(i32 %16, i32 0)
  %18 = mul nsw i32 %17, -24
  %19 = add i32 %18, %2
  %20 = add i32 %19, -24
  %21 = add nsw i32 %13, %14
  %22 = icmp slt i32 %21, 0
  br i1 %22, label %46, label %23

23:                                               ; preds = %6
  %24 = sub nsw i32 %17, %14
  %25 = add i32 %13, %3
  %26 = zext i32 %25 to i64
  %27 = and i64 %26, 1
  %28 = icmp eq i32 %25, 1
  br i1 %28, label %33, label %29

29:                                               ; preds = %23
  %30 = and i64 %26, 4294967294
  br label %57

31:                                               ; preds = %77
  %32 = icmp eq i64 %27, 0
  br i1 %32, label %46, label %33

33:                                               ; preds = %31, %23
  %34 = phi i64 [ 0, %23 ], [ %81, %31 ]
  %35 = phi i32 [ %24, %23 ], [ %82, %31 ]
  %36 = trunc i32 %25 to i1
  tail call void @llvm.assume(i1 %36)
  %37 = icmp slt i32 %35, 0
  br i1 %37, label %43, label %38

38:                                               ; preds = %33
  %39 = zext nneg i32 %35 to i64
  %40 = getelementptr inbounds nuw [4 x i8], ptr %5, i64 %39
  %41 = load i32, ptr %40, align 4, !tbaa !9
  %42 = sitofp i32 %41 to double
  br label %43

43:                                               ; preds = %38, %33
  %44 = phi double [ %42, %38 ], [ 0.000000e+00, %33 ]
  %45 = getelementptr inbounds nuw [8 x i8], ptr %8, i64 %34
  store double %44, ptr %45, align 8, !tbaa !7
  br label %46

46:                                               ; preds = %43, %31, %6
  %47 = icmp sgt i32 %3, 0
  %48 = tail call i32 @llvm.smax.i32(i32 %13, i32 0)
  %49 = add nuw i32 %48, 1
  %50 = zext i32 %49 to i64
  %51 = zext i32 %3 to i64
  %52 = and i64 %51, 1
  %53 = icmp eq i32 %3, 1
  %54 = and i64 %51, 2147483646
  %55 = icmp eq i64 %52, 0
  %56 = trunc i32 %3 to i1
  br label %85

57:                                               ; preds = %77, %29
  %58 = phi i64 [ 0, %29 ], [ %81, %77 ]
  %59 = phi i32 [ %24, %29 ], [ %82, %77 ]
  %60 = phi i64 [ 0, %29 ], [ %83, %77 ]
  %61 = icmp slt i32 %59, 0
  br i1 %61, label %67, label %62

62:                                               ; preds = %57
  %63 = zext nneg i32 %59 to i64
  %64 = getelementptr inbounds nuw [4 x i8], ptr %5, i64 %63
  %65 = load i32, ptr %64, align 4, !tbaa !9
  %66 = sitofp i32 %65 to double
  br label %67

67:                                               ; preds = %57, %62
  %68 = phi double [ %66, %62 ], [ 0.000000e+00, %57 ]
  %69 = getelementptr inbounds nuw [8 x i8], ptr %8, i64 %58
  store double %68, ptr %69, align 16, !tbaa !7
  %70 = icmp slt i32 %59, -1
  br i1 %70, label %77, label %71

71:                                               ; preds = %67
  %72 = sext i32 %59 to i64
  %73 = getelementptr [4 x i8], ptr %5, i64 %72
  %74 = getelementptr i8, ptr %73, i64 4
  %75 = load i32, ptr %74, align 4, !tbaa !9
  %76 = sitofp i32 %75 to double
  br label %77

77:                                               ; preds = %71, %67
  %78 = phi double [ %76, %71 ], [ 0.000000e+00, %67 ]
  %79 = getelementptr inbounds nuw [8 x i8], ptr %8, i64 %58
  %80 = getelementptr inbounds nuw i8, ptr %79, i64 8
  store double %78, ptr %80, align 8, !tbaa !7
  %81 = add nuw nsw i64 %58, 2
  %82 = add nsw i32 %59, 2
  %83 = add i64 %60, 2
  %84 = icmp eq i64 %83, %30
  br i1 %84, label %31, label %57, !llvm.loop !15

85:                                               ; preds = %46, %143
  %86 = phi i64 [ 0, %46 ], [ %146, %143 ]
  br i1 %47, label %87, label %143

87:                                               ; preds = %85
  %88 = trunc i64 %86 to i32
  %89 = add i32 %14, %88
  br i1 %53, label %131, label %104

90:                                               ; preds = %143
  %91 = icmp sgt i32 %20, 0
  %92 = icmp eq i32 %20, 0
  %93 = sub i32 48, %19
  %94 = sub i32 47, %19
  %95 = icmp sgt i32 %3, 0
  %96 = sext i32 %13 to i64
  %97 = zext nneg i32 %17 to i64
  %98 = getelementptr [4 x i8], ptr %5, i64 %97
  %99 = and i64 %51, 3
  %100 = icmp ult i32 %3, 4
  %101 = and i64 %51, 2147483644
  %102 = icmp eq i64 %99, 0
  %103 = icmp ne i64 %99, 0
  br label %149

104:                                              ; preds = %87, %104
  %105 = phi i64 [ %127, %104 ], [ 0, %87 ]
  %106 = phi double [ %126, %104 ], [ 0.000000e+00, %87 ]
  %107 = phi i64 [ %128, %104 ], [ 0, %87 ]
  %108 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %105
  %109 = load double, ptr %108, align 8, !tbaa !7
  %110 = trunc nuw nsw i64 %105 to i32
  %111 = sub i32 %89, %110
  %112 = sext i32 %111 to i64
  %113 = getelementptr inbounds [8 x i8], ptr %8, i64 %112
  %114 = load double, ptr %113, align 8, !tbaa !7
  %115 = fmul double %109, %114
  %116 = fadd double %106, %115
  %117 = or disjoint i64 %105, 1
  %118 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %117
  %119 = load double, ptr %118, align 8, !tbaa !7
  %120 = trunc nuw nsw i64 %117 to i32
  %121 = sub i32 %89, %120
  %122 = sext i32 %121 to i64
  %123 = getelementptr inbounds [8 x i8], ptr %8, i64 %122
  %124 = load double, ptr %123, align 8, !tbaa !7
  %125 = fmul double %119, %124
  %126 = fadd double %116, %125
  %127 = add nuw nsw i64 %105, 2
  %128 = add i64 %107, 2
  %129 = icmp eq i64 %128, %54
  br i1 %129, label %130, label %104, !llvm.loop !16

130:                                              ; preds = %104
  br i1 %55, label %143, label %131

131:                                              ; preds = %130, %87
  %132 = phi i64 [ 0, %87 ], [ %127, %130 ]
  %133 = phi double [ 0.000000e+00, %87 ], [ %126, %130 ]
  tail call void @llvm.assume(i1 %56)
  %134 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %132
  %135 = load double, ptr %134, align 8, !tbaa !7
  %136 = trunc nuw nsw i64 %132 to i32
  %137 = sub i32 %89, %136
  %138 = sext i32 %137 to i64
  %139 = getelementptr inbounds [8 x i8], ptr %8, i64 %138
  %140 = load double, ptr %139, align 8, !tbaa !7
  %141 = fmul double %135, %140
  %142 = fadd double %133, %141
  br label %143

143:                                              ; preds = %131, %130, %85
  %144 = phi double [ 0.000000e+00, %85 ], [ %126, %130 ], [ %142, %131 ]
  %145 = getelementptr inbounds nuw [8 x i8], ptr %10, i64 %86
  store double %144, ptr %145, align 8, !tbaa !7
  %146 = add nuw nsw i64 %86, 1
  %147 = icmp eq i64 %146, %50
  br i1 %147, label %90, label %85, !llvm.loop !17

148:                                              ; preds = %461
  br label %149, !llvm.loop !18

149:                                              ; preds = %148, %90
  %150 = phi i32 [ %13, %90 ], [ %392, %148 ]
  %151 = sext i32 %150 to i64
  %152 = getelementptr inbounds [8 x i8], ptr %10, i64 %151
  %153 = load double, ptr %152, align 8, !tbaa !7
  %154 = icmp sgt i32 %150, 0
  br i1 %154, label %155, label %211

155:                                              ; preds = %149
  %156 = zext nneg i32 %150 to i64
  %157 = and i64 %156, 1
  %158 = icmp eq i32 %150, 1
  br i1 %158, label %195, label %159

159:                                              ; preds = %155
  %160 = and i64 %156, 2147483646
  br label %161

161:                                              ; preds = %161, %159
  %162 = phi i64 [ 0, %159 ], [ %189, %161 ]
  %163 = phi i64 [ %156, %159 ], [ %190, %161 ]
  %164 = phi double [ %153, %159 ], [ %188, %161 ]
  %165 = phi i64 [ 0, %159 ], [ %191, %161 ]
  %166 = fmul double %164, f0x3E70000000000000
  %167 = fptosi double %166 to i32
  %168 = sitofp i32 %167 to double
  %169 = fmul nnan double %168, f0x4170000000000000
  %170 = fsub double %164, %169
  %171 = fptosi double %170 to i32
  %172 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %162
  store i32 %171, ptr %172, align 8, !tbaa !9
  %173 = getelementptr [8 x i8], ptr %10, i64 %163
  %174 = getelementptr i8, ptr %173, i64 -8
  %175 = load double, ptr %174, align 8, !tbaa !7
  %176 = fadd double %175, %168
  %177 = fmul double %176, f0x3E70000000000000
  %178 = fptosi double %177 to i32
  %179 = sitofp i32 %178 to double
  %180 = fmul nnan double %179, f0x4170000000000000
  %181 = fsub double %176, %180
  %182 = fptosi double %181 to i32
  %183 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %162
  %184 = getelementptr inbounds nuw i8, ptr %183, i64 4
  store i32 %182, ptr %184, align 4, !tbaa !9
  %185 = getelementptr [8 x i8], ptr %10, i64 %163
  %186 = getelementptr i8, ptr %185, i64 -16
  %187 = load double, ptr %186, align 8, !tbaa !7
  %188 = fadd double %187, %179
  %189 = add nuw nsw i64 %162, 2
  %190 = add nsw i64 %163, -2
  %191 = add i64 %165, 2
  %192 = icmp eq i64 %191, %160
  br i1 %192, label %193, label %161, !llvm.loop !19

193:                                              ; preds = %161
  %194 = icmp eq i64 %157, 0
  br i1 %194, label %211, label %195

195:                                              ; preds = %193, %155
  %196 = phi i64 [ 0, %155 ], [ %189, %193 ]
  %197 = phi i64 [ %156, %155 ], [ %190, %193 ]
  %198 = phi double [ %153, %155 ], [ %188, %193 ]
  %199 = trunc i32 %150 to i1
  tail call void @llvm.assume(i1 %199)
  %200 = fmul double %198, f0x3E70000000000000
  %201 = fptosi double %200 to i32
  %202 = sitofp i32 %201 to double
  %203 = fmul nnan double %202, f0x4170000000000000
  %204 = fsub double %198, %203
  %205 = fptosi double %204 to i32
  %206 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %196
  store i32 %205, ptr %206, align 4, !tbaa !9
  %207 = getelementptr [8 x i8], ptr %10, i64 %197
  %208 = getelementptr i8, ptr %207, i64 -8
  %209 = load double, ptr %208, align 8, !tbaa !7
  %210 = fadd double %209, %202
  br label %211

211:                                              ; preds = %195, %193, %149
  %212 = phi double [ %153, %149 ], [ %188, %193 ], [ %210, %195 ]
  %213 = tail call double @scalbn(double noundef %212, i32 noundef %20) #5
  %214 = fmul double %213, 1.250000e-01
  %215 = tail call double @llvm.floor.f64(double %214)
  %216 = fmul double %215, 8.000000e+00
  %217 = fsub double %213, %216
  %218 = fptosi double %217 to i32
  %219 = sitofp i32 %218 to double
  %220 = fsub double %217, %219
  br i1 %91, label %221, label %230

221:                                              ; preds = %211
  %222 = getelementptr [4 x i8], ptr %7, i64 %151
  %223 = getelementptr i8, ptr %222, i64 -4
  %224 = load i32, ptr %223, align 4, !tbaa !9
  %225 = ashr i32 %224, %93
  %226 = add nsw i32 %225, %218
  %227 = shl i32 %225, %93
  %228 = sub nsw i32 %224, %227
  store i32 %228, ptr %223, align 4, !tbaa !9
  %229 = ashr i32 %228, %94
  br label %238

230:                                              ; preds = %211
  br i1 %92, label %231, label %236

231:                                              ; preds = %230
  %232 = getelementptr [4 x i8], ptr %7, i64 %151
  %233 = getelementptr i8, ptr %232, i64 -4
  %234 = load i32, ptr %233, align 4, !tbaa !9
  %235 = ashr i32 %234, 23
  br label %238

236:                                              ; preds = %230
  %237 = fcmp ult double %220, 5.000000e-01
  br i1 %237, label %311, label %242

238:                                              ; preds = %231, %221
  %239 = phi i32 [ %226, %221 ], [ %218, %231 ]
  %240 = phi i32 [ %229, %221 ], [ %235, %231 ]
  %241 = icmp sgt i32 %240, 0
  br i1 %241, label %242, label %311

242:                                              ; preds = %236, %238
  %243 = phi i32 [ %240, %238 ], [ 2, %236 ]
  %244 = phi i32 [ %239, %238 ], [ %218, %236 ]
  %245 = add nsw i32 %244, 1
  br i1 %154, label %246, label %294

246:                                              ; preds = %242
  %247 = zext nneg i32 %150 to i64
  %248 = and i64 %247, 1
  %249 = icmp eq i32 %150, 1
  br i1 %249, label %282, label %250

250:                                              ; preds = %246
  %251 = and i64 %247, 2147483646
  br label %252

252:                                              ; preds = %274, %250
  %253 = phi i64 [ 0, %250 ], [ %277, %274 ]
  %254 = phi i32 [ 0, %250 ], [ %276, %274 ]
  %255 = phi i64 [ 0, %250 ], [ %278, %274 ]
  %256 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %253
  %257 = load i32, ptr %256, align 8, !tbaa !9
  %258 = icmp eq i32 %254, 0
  br i1 %258, label %259, label %261

259:                                              ; preds = %252
  %260 = icmp eq i32 %257, 0
  br i1 %260, label %264, label %261

261:                                              ; preds = %252, %259
  %262 = phi i32 [ 16777216, %259 ], [ 16777215, %252 ]
  %263 = sub nsw i32 %262, %257
  store i32 %263, ptr %256, align 8, !tbaa !9
  br label %264

264:                                              ; preds = %261, %259
  %265 = phi i1 [ true, %259 ], [ false, %261 ]
  %266 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %253
  %267 = getelementptr inbounds nuw i8, ptr %266, i64 4
  %268 = load i32, ptr %267, align 4, !tbaa !9
  br i1 %265, label %269, label %271

269:                                              ; preds = %264
  %270 = icmp eq i32 %268, 0
  br i1 %270, label %274, label %271

271:                                              ; preds = %269, %264
  %272 = phi i32 [ 16777216, %269 ], [ 16777215, %264 ]
  %273 = sub nsw i32 %272, %268
  store i32 %273, ptr %267, align 4, !tbaa !9
  br label %274

274:                                              ; preds = %271, %269
  %275 = phi i1 [ true, %269 ], [ false, %271 ]
  %276 = phi i32 [ 0, %269 ], [ 1, %271 ]
  %277 = add nuw nsw i64 %253, 2
  %278 = add i64 %255, 2
  %279 = icmp eq i64 %278, %251
  br i1 %279, label %280, label %252, !llvm.loop !20

280:                                              ; preds = %274
  %281 = icmp eq i64 %248, 0
  br i1 %281, label %294, label %282

282:                                              ; preds = %280, %246
  %283 = phi i64 [ 0, %246 ], [ %277, %280 ]
  %284 = phi i32 [ 0, %246 ], [ %276, %280 ]
  %285 = trunc i32 %150 to i1
  tail call void @llvm.assume(i1 %285)
  %286 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %283
  %287 = load i32, ptr %286, align 4, !tbaa !9
  %288 = icmp eq i32 %284, 0
  br i1 %288, label %289, label %291

289:                                              ; preds = %282
  %290 = icmp eq i32 %287, 0
  br i1 %290, label %294, label %291

291:                                              ; preds = %289, %282
  %292 = phi i32 [ 16777216, %289 ], [ 16777215, %282 ]
  %293 = sub nsw i32 %292, %287
  store i32 %293, ptr %286, align 4, !tbaa !9
  br label %294

294:                                              ; preds = %280, %291, %289, %242
  %295 = phi i1 [ true, %242 ], [ %275, %280 ], [ true, %289 ], [ false, %291 ]
  br i1 %91, label %296, label %304

296:                                              ; preds = %294
  switch i32 %20, label %304 [
    i32 1, label %298
    i32 2, label %297
  ]

297:                                              ; preds = %296
  br label %298

298:                                              ; preds = %296, %297
  %299 = phi i32 [ 4194303, %297 ], [ 8388607, %296 ]
  %300 = getelementptr [4 x i8], ptr %7, i64 %151
  %301 = getelementptr i8, ptr %300, i64 -4
  %302 = load i32, ptr %301, align 4, !tbaa !9
  %303 = and i32 %302, %299
  store i32 %303, ptr %301, align 4, !tbaa !9
  br label %304

304:                                              ; preds = %298, %296, %294
  %305 = icmp eq i32 %243, 2
  br i1 %305, label %306, label %311

306:                                              ; preds = %304
  %307 = fsub double 1.000000e+00, %220
  br i1 %295, label %311, label %308

308:                                              ; preds = %306
  %309 = tail call double @scalbn(double noundef 1.000000e+00, i32 noundef %20) #5
  %310 = fsub double %307, %309
  br label %311

311:                                              ; preds = %236, %304, %308, %306, %238
  %312 = phi i32 [ 2, %308 ], [ 2, %306 ], [ %243, %304 ], [ %240, %238 ], [ 0, %236 ]
  %313 = phi i32 [ %245, %308 ], [ %245, %306 ], [ %245, %304 ], [ %239, %238 ], [ %218, %236 ]
  %314 = phi double [ %310, %308 ], [ %307, %306 ], [ %220, %304 ], [ %220, %238 ], [ %220, %236 ]
  %315 = fcmp oeq double %314, 0.000000e+00
  br i1 %315, label %316, label %473

316:                                              ; preds = %311
  %317 = icmp sgt i32 %150, %13
  br i1 %317, label %318, label %382

318:                                              ; preds = %316
  %319 = sub nsw i64 %151, %96
  %320 = and i64 %319, 7
  %321 = sub nsw i64 %96, %151
  %322 = icmp ugt i64 %321, -8
  br i1 %322, label %365, label %323

323:                                              ; preds = %318
  %324 = and i64 %319, -8
  br label %325

325:                                              ; preds = %325, %323
  %326 = phi i64 [ %151, %323 ], [ %357, %325 ]
  %327 = phi i32 [ 0, %323 ], [ %360, %325 ]
  %328 = phi i64 [ 0, %323 ], [ %361, %325 ]
  %329 = getelementptr [4 x i8], ptr %7, i64 %326
  %330 = getelementptr i8, ptr %329, i64 -4
  %331 = load i32, ptr %330, align 4, !tbaa !9
  %332 = or i32 %331, %327
  %333 = getelementptr [4 x i8], ptr %7, i64 %326
  %334 = getelementptr i8, ptr %333, i64 -8
  %335 = load i32, ptr %334, align 4, !tbaa !9
  %336 = or i32 %335, %332
  %337 = getelementptr [4 x i8], ptr %7, i64 %326
  %338 = getelementptr i8, ptr %337, i64 -12
  %339 = load i32, ptr %338, align 4, !tbaa !9
  %340 = or i32 %339, %336
  %341 = getelementptr [4 x i8], ptr %7, i64 %326
  %342 = getelementptr i8, ptr %341, i64 -16
  %343 = load i32, ptr %342, align 4, !tbaa !9
  %344 = or i32 %343, %340
  %345 = getelementptr [4 x i8], ptr %7, i64 %326
  %346 = getelementptr i8, ptr %345, i64 -20
  %347 = load i32, ptr %346, align 4, !tbaa !9
  %348 = or i32 %347, %344
  %349 = getelementptr [4 x i8], ptr %7, i64 %326
  %350 = getelementptr i8, ptr %349, i64 -24
  %351 = load i32, ptr %350, align 4, !tbaa !9
  %352 = or i32 %351, %348
  %353 = getelementptr [4 x i8], ptr %7, i64 %326
  %354 = getelementptr i8, ptr %353, i64 -28
  %355 = load i32, ptr %354, align 4, !tbaa !9
  %356 = or i32 %355, %352
  %357 = add nsw i64 %326, -8
  %358 = getelementptr inbounds [4 x i8], ptr %7, i64 %357
  %359 = load i32, ptr %358, align 4, !tbaa !9
  %360 = or i32 %359, %356
  %361 = add i64 %328, 8
  %362 = icmp eq i64 %361, %324
  br i1 %362, label %363, label %325, !llvm.loop !21

363:                                              ; preds = %325
  %364 = icmp eq i64 %320, 0
  br i1 %364, label %379, label %365

365:                                              ; preds = %363, %318
  %366 = phi i64 [ %151, %318 ], [ %357, %363 ]
  %367 = phi i32 [ 0, %318 ], [ %360, %363 ]
  %368 = icmp ne i64 %320, 0
  tail call void @llvm.assume(i1 %368)
  br label %369

369:                                              ; preds = %369, %365
  %370 = phi i64 [ %373, %369 ], [ %366, %365 ]
  %371 = phi i32 [ %376, %369 ], [ %367, %365 ]
  %372 = phi i64 [ %377, %369 ], [ 0, %365 ]
  %373 = add nsw i64 %370, -1
  %374 = getelementptr inbounds [4 x i8], ptr %7, i64 %373
  %375 = load i32, ptr %374, align 4, !tbaa !9
  %376 = or i32 %375, %371
  %377 = add i64 %372, 1
  %378 = icmp eq i64 %377, %320
  br i1 %378, label %379, label %369, !llvm.loop !22

379:                                              ; preds = %369, %363
  %380 = phi i32 [ %360, %363 ], [ %376, %369 ]
  %381 = icmp eq i32 %380, 0
  br i1 %381, label %382, label %465

382:                                              ; preds = %316, %379
  br label %383

383:                                              ; preds = %382, %383
  %384 = phi i64 [ %389, %383 ], [ 1, %382 ]
  %385 = sub nsw i64 %96, %384
  %386 = getelementptr inbounds [4 x i8], ptr %7, i64 %385
  %387 = load i32, ptr %386, align 4, !tbaa !9
  %388 = icmp eq i32 %387, 0
  %389 = add nuw nsw i64 %384, 1
  br i1 %388, label %383, label %390, !llvm.loop !24

390:                                              ; preds = %383
  %391 = trunc nuw nsw i64 %384 to i32
  %392 = add nsw i32 %150, %391
  %393 = sext i32 %392 to i64
  br label %394

394:                                              ; preds = %390, %461
  %395 = phi i64 [ %151, %390 ], [ %396, %461 ]
  %396 = add nsw i64 %395, 1
  %397 = getelementptr [4 x i8], ptr %98, i64 %396
  %398 = load i32, ptr %397, align 4, !tbaa !9
  %399 = sitofp i32 %398 to double
  %400 = trunc nsw i64 %395 to i32
  %401 = add i32 %3, %400
  %402 = sext i32 %401 to i64
  %403 = getelementptr inbounds [8 x i8], ptr %8, i64 %402
  store double %399, ptr %403, align 8, !tbaa !7
  br i1 %95, label %404, label %461

404:                                              ; preds = %394
  br i1 %100, label %444, label %405

405:                                              ; preds = %404, %405
  %406 = phi i64 [ %440, %405 ], [ 0, %404 ]
  %407 = phi double [ %439, %405 ], [ 0.000000e+00, %404 ]
  %408 = phi i64 [ %441, %405 ], [ 0, %404 ]
  %409 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %406
  %410 = load double, ptr %409, align 8, !tbaa !7
  %411 = sub nsw i64 %402, %406
  %412 = getelementptr inbounds [8 x i8], ptr %8, i64 %411
  %413 = load double, ptr %412, align 8, !tbaa !7
  %414 = fmul double %410, %413
  %415 = fadd double %407, %414
  %416 = or disjoint i64 %406, 1
  %417 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %416
  %418 = load double, ptr %417, align 8, !tbaa !7
  %419 = sub nsw i64 %402, %416
  %420 = getelementptr inbounds [8 x i8], ptr %8, i64 %419
  %421 = load double, ptr %420, align 8, !tbaa !7
  %422 = fmul double %418, %421
  %423 = fadd double %415, %422
  %424 = or disjoint i64 %406, 2
  %425 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %424
  %426 = load double, ptr %425, align 8, !tbaa !7
  %427 = sub nsw i64 %402, %424
  %428 = getelementptr inbounds [8 x i8], ptr %8, i64 %427
  %429 = load double, ptr %428, align 8, !tbaa !7
  %430 = fmul double %426, %429
  %431 = fadd double %423, %430
  %432 = or disjoint i64 %406, 3
  %433 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %432
  %434 = load double, ptr %433, align 8, !tbaa !7
  %435 = sub nsw i64 %402, %432
  %436 = getelementptr inbounds [8 x i8], ptr %8, i64 %435
  %437 = load double, ptr %436, align 8, !tbaa !7
  %438 = fmul double %434, %437
  %439 = fadd double %431, %438
  %440 = add nuw nsw i64 %406, 4
  %441 = add i64 %408, 4
  %442 = icmp eq i64 %441, %101
  br i1 %442, label %443, label %405, !llvm.loop !25

443:                                              ; preds = %405
  br i1 %102, label %461, label %444

444:                                              ; preds = %443, %404
  %445 = phi i64 [ 0, %404 ], [ %440, %443 ]
  %446 = phi double [ 0.000000e+00, %404 ], [ %439, %443 ]
  tail call void @llvm.assume(i1 %103)
  br label %447

447:                                              ; preds = %447, %444
  %448 = phi i64 [ %458, %447 ], [ %445, %444 ]
  %449 = phi double [ %457, %447 ], [ %446, %444 ]
  %450 = phi i64 [ %459, %447 ], [ 0, %444 ]
  %451 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %448
  %452 = load double, ptr %451, align 8, !tbaa !7
  %453 = sub nsw i64 %402, %448
  %454 = getelementptr inbounds [8 x i8], ptr %8, i64 %453
  %455 = load double, ptr %454, align 8, !tbaa !7
  %456 = fmul double %452, %455
  %457 = fadd double %449, %456
  %458 = add nuw nsw i64 %448, 1
  %459 = add i64 %450, 1
  %460 = icmp eq i64 %459, %99
  br i1 %460, label %461, label %447, !llvm.loop !26

461:                                              ; preds = %443, %447, %394
  %462 = phi double [ 0.000000e+00, %394 ], [ %439, %443 ], [ %457, %447 ]
  %463 = getelementptr inbounds [8 x i8], ptr %10, i64 %396
  store double %462, ptr %463, align 8, !tbaa !7
  %464 = icmp slt i64 %396, %393
  br i1 %464, label %394, label %148, !llvm.loop !18

465:                                              ; preds = %379, %465
  %466 = phi i64 [ %469, %465 ], [ %151, %379 ]
  %467 = phi i32 [ %468, %465 ], [ %20, %379 ]
  %468 = add nsw i32 %467, -24
  %469 = add nsw i64 %466, -1
  %470 = getelementptr inbounds [4 x i8], ptr %7, i64 %469
  %471 = load i32, ptr %470, align 4, !tbaa !9
  %472 = icmp eq i32 %471, 0
  br i1 %472, label %465, label %491, !llvm.loop !27

473:                                              ; preds = %311
  %474 = sub i32 24, %19
  %475 = tail call double @scalbn(double noundef %314, i32 noundef %474) #5
  %476 = fcmp ult double %475, f0x4170000000000000
  br i1 %476, label %488, label %477

477:                                              ; preds = %473
  %478 = fmul nnan double %475, f0x3E70000000000000
  %479 = fptosi double %478 to i32
  %480 = sitofp i32 %479 to double
  %481 = fmul nnan double %480, f0x4170000000000000
  %482 = fsub double %475, %481
  %483 = fptosi double %482 to i32
  %484 = getelementptr inbounds [4 x i8], ptr %7, i64 %151
  store i32 %483, ptr %484, align 4, !tbaa !9
  %485 = add nsw i32 %150, 1
  %486 = sext i32 %485 to i64
  %487 = getelementptr inbounds [4 x i8], ptr %7, i64 %486
  store i32 %479, ptr %487, align 4, !tbaa !9
  br label %493

488:                                              ; preds = %473
  %489 = fptosi double %475 to i32
  %490 = getelementptr inbounds [4 x i8], ptr %7, i64 %151
  store i32 %489, ptr %490, align 4, !tbaa !9
  br label %493

491:                                              ; preds = %465
  %492 = trunc nsw i64 %469 to i32
  br label %493

493:                                              ; preds = %491, %477, %488
  %494 = phi i32 [ %150, %488 ], [ %485, %477 ], [ %492, %491 ]
  %495 = phi i32 [ %20, %488 ], [ %19, %477 ], [ %468, %491 ]
  %496 = tail call double @scalbn(double noundef 1.000000e+00, i32 noundef %495) #5
  %497 = icmp sgt i32 %494, -1
  br i1 %497, label %498, label %608

498:                                              ; preds = %493
  %499 = zext nneg i32 %494 to i64
  %500 = and i64 %499, 1
  %501 = icmp eq i64 %500, 0
  br i1 %501, label %502, label %510

502:                                              ; preds = %498
  %503 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %499
  %504 = load i32, ptr %503, align 4, !tbaa !9
  %505 = sitofp i32 %504 to double
  %506 = fmul double %496, %505
  %507 = getelementptr inbounds nuw [8 x i8], ptr %10, i64 %499
  store double %506, ptr %507, align 8, !tbaa !7
  %508 = fmul double %496, f0x3E70000000000000
  %509 = add nsw i64 %499, -1
  br label %510

510:                                              ; preds = %502, %498
  %511 = phi i64 [ %499, %498 ], [ %509, %502 ]
  %512 = phi double [ %496, %498 ], [ %508, %502 ]
  %513 = icmp eq i32 %494, 0
  br i1 %513, label %514, label %516

514:                                              ; preds = %516, %510
  %515 = zext nneg i32 %494 to i64
  br label %534

516:                                              ; preds = %510, %516
  %517 = phi i64 [ %532, %516 ], [ %511, %510 ]
  %518 = phi double [ %531, %516 ], [ %512, %510 ]
  %519 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %517
  %520 = load i32, ptr %519, align 4, !tbaa !9
  %521 = sitofp i32 %520 to double
  %522 = fmul double %518, %521
  %523 = getelementptr inbounds nuw [8 x i8], ptr %10, i64 %517
  store double %522, ptr %523, align 8, !tbaa !7
  %524 = fmul double %518, f0x3E70000000000000
  %525 = add nsw i64 %517, -1
  %526 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %525
  %527 = load i32, ptr %526, align 4, !tbaa !9
  %528 = sitofp i32 %527 to double
  %529 = fmul double %524, %528
  %530 = getelementptr inbounds nuw [8 x i8], ptr %10, i64 %525
  store double %529, ptr %530, align 8, !tbaa !7
  %531 = fmul double %524, f0x3E70000000000000
  %532 = add nsw i64 %517, -2
  %533 = icmp eq i64 %525, 0
  br i1 %533, label %514, label %516, !llvm.loop !28

534:                                              ; preds = %514, %602
  %535 = phi i64 [ %515, %514 ], [ %606, %602 ]
  %536 = trunc i64 %535 to i32
  %537 = sub i32 %494, %536
  %538 = freeze i32 %537
  %539 = tail call i32 @llvm.smin.i32(i32 %13, i32 %538)
  %540 = icmp slt i32 %539, 0
  br i1 %540, label %602, label %541

541:                                              ; preds = %534
  %542 = add nuw i32 %539, 1
  %543 = zext i32 %542 to i64
  %544 = getelementptr [8 x i8], ptr %10, i64 %535
  %545 = and i64 %543, 3
  %546 = icmp ult i32 %539, 3
  br i1 %546, label %585, label %547

547:                                              ; preds = %541
  %548 = and i64 %543, 4294967292
  br label %549

549:                                              ; preds = %549, %547
  %550 = phi i64 [ 0, %547 ], [ %580, %549 ]
  %551 = phi double [ 0.000000e+00, %547 ], [ %579, %549 ]
  %552 = phi i64 [ 0, %547 ], [ %581, %549 ]
  %553 = getelementptr inbounds nuw [8 x i8], ptr @PIo2, i64 %550
  %554 = load double, ptr %553, align 16, !tbaa !7
  %555 = getelementptr [8 x i8], ptr %544, i64 %550
  %556 = load double, ptr %555, align 8, !tbaa !7
  %557 = fmul double %554, %556
  %558 = fadd double %551, %557
  %559 = or disjoint i64 %550, 1
  %560 = getelementptr inbounds nuw [8 x i8], ptr @PIo2, i64 %559
  %561 = load double, ptr %560, align 8, !tbaa !7
  %562 = getelementptr [8 x i8], ptr %544, i64 %559
  %563 = load double, ptr %562, align 8, !tbaa !7
  %564 = fmul double %561, %563
  %565 = fadd double %558, %564
  %566 = or disjoint i64 %550, 2
  %567 = getelementptr inbounds nuw [8 x i8], ptr @PIo2, i64 %566
  %568 = load double, ptr %567, align 16, !tbaa !7
  %569 = getelementptr [8 x i8], ptr %544, i64 %566
  %570 = load double, ptr %569, align 8, !tbaa !7
  %571 = fmul double %568, %570
  %572 = fadd double %565, %571
  %573 = or disjoint i64 %550, 3
  %574 = getelementptr inbounds nuw [8 x i8], ptr @PIo2, i64 %573
  %575 = load double, ptr %574, align 8, !tbaa !7
  %576 = getelementptr [8 x i8], ptr %544, i64 %573
  %577 = load double, ptr %576, align 8, !tbaa !7
  %578 = fmul double %575, %577
  %579 = fadd double %572, %578
  %580 = add nuw nsw i64 %550, 4
  %581 = add i64 %552, 4
  %582 = icmp eq i64 %581, %548
  br i1 %582, label %583, label %549, !llvm.loop !29

583:                                              ; preds = %549
  %584 = icmp eq i64 %545, 0
  br i1 %584, label %602, label %585

585:                                              ; preds = %583, %541
  %586 = phi i64 [ 0, %541 ], [ %580, %583 ]
  %587 = phi double [ 0.000000e+00, %541 ], [ %579, %583 ]
  %588 = icmp ne i64 %545, 0
  tail call void @llvm.assume(i1 %588)
  br label %589

589:                                              ; preds = %589, %585
  %590 = phi i64 [ %586, %585 ], [ %599, %589 ]
  %591 = phi double [ %587, %585 ], [ %598, %589 ]
  %592 = phi i64 [ 0, %585 ], [ %600, %589 ]
  %593 = getelementptr inbounds nuw [8 x i8], ptr @PIo2, i64 %590
  %594 = load double, ptr %593, align 8, !tbaa !7
  %595 = getelementptr [8 x i8], ptr %544, i64 %590
  %596 = load double, ptr %595, align 8, !tbaa !7
  %597 = fmul double %594, %596
  %598 = fadd double %591, %597
  %599 = add nuw nsw i64 %590, 1
  %600 = add i64 %592, 1
  %601 = icmp eq i64 %600, %545
  br i1 %601, label %602, label %589, !llvm.loop !30

602:                                              ; preds = %583, %589, %534
  %603 = phi double [ 0.000000e+00, %534 ], [ %579, %583 ], [ %598, %589 ]
  %604 = sext i32 %538 to i64
  %605 = getelementptr inbounds [8 x i8], ptr %9, i64 %604
  store double %603, ptr %605, align 8, !tbaa !7
  %606 = add nsw i64 %535, -1
  %607 = icmp sgt i64 %535, 0
  br i1 %607, label %534, label %608, !llvm.loop !31

608:                                              ; preds = %602, %493
  switch i32 %4, label %885 [
    i32 0, label %630
    i32 1, label %692
    i32 2, label %692
    i32 3, label %609
  ]

609:                                              ; preds = %608
  %610 = icmp sgt i32 %494, 0
  br i1 %610, label %611, label %868

611:                                              ; preds = %609
  %612 = zext nneg i32 %494 to i64
  %613 = shl nuw nsw i64 %612, 3
  %614 = getelementptr i8, ptr %9, i64 %613
  %615 = load double, ptr %614, align 8
  %616 = and i64 %612, 1
  %617 = icmp eq i64 %616, 0
  br i1 %617, label %626, label %618

618:                                              ; preds = %611
  %619 = getelementptr [8 x i8], ptr %9, i64 %612
  %620 = getelementptr i8, ptr %619, i64 -8
  %621 = load double, ptr %620, align 8, !tbaa !7
  %622 = fadd double %621, %615
  %623 = fsub double %621, %622
  %624 = fadd double %615, %623
  store double %624, ptr %619, align 8, !tbaa !7
  store double %622, ptr %620, align 8, !tbaa !7
  %625 = add nsw i64 %612, -1
  br label %626

626:                                              ; preds = %618, %611
  %627 = phi double [ %615, %611 ], [ %622, %618 ]
  %628 = phi i64 [ %612, %611 ], [ %625, %618 ]
  %629 = icmp eq i32 %494, 1
  br i1 %629, label %868, label %829

630:                                              ; preds = %608
  br i1 %497, label %631, label %687

631:                                              ; preds = %630
  %632 = zext nneg i32 %494 to i64
  %633 = add nuw nsw i64 %632, 1
  %634 = and i64 %633, 7
  %635 = icmp eq i64 %634, 0
  br i1 %635, label %646, label %636

636:                                              ; preds = %631, %636
  %637 = phi i64 [ %643, %636 ], [ %632, %631 ]
  %638 = phi double [ %642, %636 ], [ 0.000000e+00, %631 ]
  %639 = phi i64 [ %644, %636 ], [ 0, %631 ]
  %640 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %637
  %641 = load double, ptr %640, align 8, !tbaa !7
  %642 = fadd double %638, %641
  %643 = add nsw i64 %637, -1
  %644 = add i64 %639, 1
  %645 = icmp eq i64 %644, %634
  br i1 %645, label %646, label %636, !llvm.loop !32

646:                                              ; preds = %636, %631
  %647 = phi double [ poison, %631 ], [ %642, %636 ]
  %648 = phi i64 [ %632, %631 ], [ %643, %636 ]
  %649 = phi double [ 0.000000e+00, %631 ], [ %642, %636 ]
  %650 = icmp ult i32 %494, 7
  br i1 %650, label %687, label %651

651:                                              ; preds = %646, %651
  %652 = phi i64 [ %685, %651 ], [ %648, %646 ]
  %653 = phi double [ %684, %651 ], [ %649, %646 ]
  %654 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %652
  %655 = load double, ptr %654, align 8, !tbaa !7
  %656 = fadd double %653, %655
  %657 = getelementptr [8 x i8], ptr %9, i64 %652
  %658 = getelementptr i8, ptr %657, i64 -8
  %659 = load double, ptr %658, align 8, !tbaa !7
  %660 = fadd double %656, %659
  %661 = getelementptr [8 x i8], ptr %9, i64 %652
  %662 = getelementptr i8, ptr %661, i64 -16
  %663 = load double, ptr %662, align 8, !tbaa !7
  %664 = fadd double %660, %663
  %665 = getelementptr [8 x i8], ptr %9, i64 %652
  %666 = getelementptr i8, ptr %665, i64 -24
  %667 = load double, ptr %666, align 8, !tbaa !7
  %668 = fadd double %664, %667
  %669 = getelementptr [8 x i8], ptr %9, i64 %652
  %670 = getelementptr i8, ptr %669, i64 -32
  %671 = load double, ptr %670, align 8, !tbaa !7
  %672 = fadd double %668, %671
  %673 = getelementptr [8 x i8], ptr %9, i64 %652
  %674 = getelementptr i8, ptr %673, i64 -40
  %675 = load double, ptr %674, align 8, !tbaa !7
  %676 = fadd double %672, %675
  %677 = getelementptr [8 x i8], ptr %9, i64 %652
  %678 = getelementptr i8, ptr %677, i64 -48
  %679 = load double, ptr %678, align 8, !tbaa !7
  %680 = fadd double %676, %679
  %681 = add nsw i64 %652, -7
  %682 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %681
  %683 = load double, ptr %682, align 8, !tbaa !7
  %684 = fadd double %680, %683
  %685 = add nsw i64 %652, -8
  %686 = icmp eq i64 %681, 0
  br i1 %686, label %687, label %651, !llvm.loop !33

687:                                              ; preds = %646, %651, %630
  %688 = phi double [ 0.000000e+00, %630 ], [ %647, %646 ], [ %684, %651 ]
  %689 = icmp eq i32 %312, 0
  %690 = fneg double %688
  %691 = select i1 %689, double %688, double %690
  store double %691, ptr %1, align 8, !tbaa !7
  br label %885

692:                                              ; preds = %608, %608
  br i1 %497, label %693, label %749

693:                                              ; preds = %692
  %694 = zext nneg i32 %494 to i64
  %695 = add nuw nsw i64 %694, 1
  %696 = and i64 %695, 7
  %697 = icmp eq i64 %696, 0
  br i1 %697, label %708, label %698

698:                                              ; preds = %693, %698
  %699 = phi i64 [ %705, %698 ], [ %694, %693 ]
  %700 = phi double [ %704, %698 ], [ 0.000000e+00, %693 ]
  %701 = phi i64 [ %706, %698 ], [ 0, %693 ]
  %702 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %699
  %703 = load double, ptr %702, align 8, !tbaa !7
  %704 = fadd double %700, %703
  %705 = add nsw i64 %699, -1
  %706 = add i64 %701, 1
  %707 = icmp eq i64 %706, %696
  br i1 %707, label %708, label %698, !llvm.loop !34

708:                                              ; preds = %698, %693
  %709 = phi double [ poison, %693 ], [ %704, %698 ]
  %710 = phi i64 [ %694, %693 ], [ %705, %698 ]
  %711 = phi double [ 0.000000e+00, %693 ], [ %704, %698 ]
  %712 = icmp ult i32 %494, 7
  br i1 %712, label %749, label %713

713:                                              ; preds = %708, %713
  %714 = phi i64 [ %747, %713 ], [ %710, %708 ]
  %715 = phi double [ %746, %713 ], [ %711, %708 ]
  %716 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %714
  %717 = load double, ptr %716, align 8, !tbaa !7
  %718 = fadd double %715, %717
  %719 = getelementptr [8 x i8], ptr %9, i64 %714
  %720 = getelementptr i8, ptr %719, i64 -8
  %721 = load double, ptr %720, align 8, !tbaa !7
  %722 = fadd double %718, %721
  %723 = getelementptr [8 x i8], ptr %9, i64 %714
  %724 = getelementptr i8, ptr %723, i64 -16
  %725 = load double, ptr %724, align 8, !tbaa !7
  %726 = fadd double %722, %725
  %727 = getelementptr [8 x i8], ptr %9, i64 %714
  %728 = getelementptr i8, ptr %727, i64 -24
  %729 = load double, ptr %728, align 8, !tbaa !7
  %730 = fadd double %726, %729
  %731 = getelementptr [8 x i8], ptr %9, i64 %714
  %732 = getelementptr i8, ptr %731, i64 -32
  %733 = load double, ptr %732, align 8, !tbaa !7
  %734 = fadd double %730, %733
  %735 = getelementptr [8 x i8], ptr %9, i64 %714
  %736 = getelementptr i8, ptr %735, i64 -40
  %737 = load double, ptr %736, align 8, !tbaa !7
  %738 = fadd double %734, %737
  %739 = getelementptr [8 x i8], ptr %9, i64 %714
  %740 = getelementptr i8, ptr %739, i64 -48
  %741 = load double, ptr %740, align 8, !tbaa !7
  %742 = fadd double %738, %741
  %743 = add nsw i64 %714, -7
  %744 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %743
  %745 = load double, ptr %744, align 8, !tbaa !7
  %746 = fadd double %742, %745
  %747 = add nsw i64 %714, -8
  %748 = icmp eq i64 %743, 0
  br i1 %748, label %749, label %713, !llvm.loop !35

749:                                              ; preds = %708, %713, %692
  %750 = phi double [ 0.000000e+00, %692 ], [ %709, %708 ], [ %746, %713 ]
  %751 = icmp eq i32 %312, 0
  %752 = fneg double %750
  %753 = select i1 %751, double %750, double %752
  store double %753, ptr %1, align 8, !tbaa !7
  %754 = load double, ptr %9, align 16, !tbaa !7
  %755 = fsub double %754, %750
  %756 = icmp slt i32 %494, 1
  br i1 %756, label %817, label %757

757:                                              ; preds = %749
  %758 = zext nneg i32 %494 to i64
  %759 = and i64 %758, 7
  %760 = icmp ult i32 %494, 8
  br i1 %760, label %803, label %761

761:                                              ; preds = %757
  %762 = and i64 %758, 2147483640
  br label %763

763:                                              ; preds = %763, %761
  %764 = phi i64 [ 1, %761 ], [ %798, %763 ]
  %765 = phi double [ %755, %761 ], [ %797, %763 ]
  %766 = phi i64 [ 0, %761 ], [ %799, %763 ]
  %767 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %764
  %768 = load double, ptr %767, align 8, !tbaa !7
  %769 = fadd double %765, %768
  %770 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %764
  %771 = getelementptr inbounds nuw i8, ptr %770, i64 8
  %772 = load double, ptr %771, align 8, !tbaa !7
  %773 = fadd double %769, %772
  %774 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %764
  %775 = getelementptr inbounds nuw i8, ptr %774, i64 16
  %776 = load double, ptr %775, align 8, !tbaa !7
  %777 = fadd double %773, %776
  %778 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %764
  %779 = getelementptr inbounds nuw i8, ptr %778, i64 24
  %780 = load double, ptr %779, align 8, !tbaa !7
  %781 = fadd double %777, %780
  %782 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %764
  %783 = getelementptr inbounds nuw i8, ptr %782, i64 32
  %784 = load double, ptr %783, align 8, !tbaa !7
  %785 = fadd double %781, %784
  %786 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %764
  %787 = getelementptr inbounds nuw i8, ptr %786, i64 40
  %788 = load double, ptr %787, align 8, !tbaa !7
  %789 = fadd double %785, %788
  %790 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %764
  %791 = getelementptr inbounds nuw i8, ptr %790, i64 48
  %792 = load double, ptr %791, align 8, !tbaa !7
  %793 = fadd double %789, %792
  %794 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %764
  %795 = getelementptr inbounds nuw i8, ptr %794, i64 56
  %796 = load double, ptr %795, align 8, !tbaa !7
  %797 = fadd double %793, %796
  %798 = add nuw nsw i64 %764, 8
  %799 = add i64 %766, 8
  %800 = icmp eq i64 %799, %762
  br i1 %800, label %801, label %763, !llvm.loop !36

801:                                              ; preds = %763
  %802 = icmp eq i64 %759, 0
  br i1 %802, label %817, label %803

803:                                              ; preds = %801, %757
  %804 = phi i64 [ 1, %757 ], [ %798, %801 ]
  %805 = phi double [ %755, %757 ], [ %797, %801 ]
  %806 = icmp ne i64 %759, 0
  tail call void @llvm.assume(i1 %806)
  br label %807

807:                                              ; preds = %807, %803
  %808 = phi i64 [ %804, %803 ], [ %814, %807 ]
  %809 = phi double [ %805, %803 ], [ %813, %807 ]
  %810 = phi i64 [ 0, %803 ], [ %815, %807 ]
  %811 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %808
  %812 = load double, ptr %811, align 8, !tbaa !7
  %813 = fadd double %809, %812
  %814 = add nuw nsw i64 %808, 1
  %815 = add i64 %810, 1
  %816 = icmp eq i64 %815, %759
  br i1 %816, label %817, label %807, !llvm.loop !37

817:                                              ; preds = %801, %807, %749
  %818 = phi double [ %755, %749 ], [ %797, %801 ], [ %813, %807 ]
  %819 = fneg double %818
  %820 = select i1 %751, double %818, double %819
  %821 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %820, ptr %821, align 8, !tbaa !7
  br label %885

822:                                              ; preds = %829
  %823 = icmp eq i32 %494, 1
  br i1 %823, label %868, label %824

824:                                              ; preds = %822
  %825 = zext nneg i32 %494 to i64
  %826 = shl nuw nsw i64 %612, 3
  %827 = getelementptr i8, ptr %9, i64 %826
  %828 = load double, ptr %827, align 8
  br label %849

829:                                              ; preds = %626, %829
  %830 = phi double [ %842, %829 ], [ %627, %626 ]
  %831 = phi i64 [ %845, %829 ], [ %628, %626 ]
  %832 = getelementptr [8 x i8], ptr %9, i64 %831
  %833 = getelementptr i8, ptr %832, i64 -8
  %834 = load double, ptr %833, align 8, !tbaa !7
  %835 = fadd double %834, %830
  %836 = fsub double %834, %835
  %837 = fadd double %830, %836
  store double %837, ptr %832, align 8, !tbaa !7
  store double %835, ptr %833, align 8, !tbaa !7
  %838 = getelementptr [8 x i8], ptr %9, i64 %831
  %839 = getelementptr i8, ptr %838, i64 -8
  %840 = getelementptr i8, ptr %838, i64 -16
  %841 = load double, ptr %840, align 8, !tbaa !7
  %842 = fadd double %841, %835
  %843 = fsub double %841, %842
  %844 = fadd double %835, %843
  store double %844, ptr %839, align 8, !tbaa !7
  store double %842, ptr %840, align 8, !tbaa !7
  %845 = add nsw i64 %831, -2
  %846 = icmp sgt i64 %831, 2
  br i1 %846, label %829, label %822, !llvm.loop !38

847:                                              ; preds = %849
  %848 = zext nneg i32 %494 to i64
  br label %860

849:                                              ; preds = %824, %849
  %850 = phi double [ %828, %824 ], [ %855, %849 ]
  %851 = phi i64 [ %825, %824 ], [ %858, %849 ]
  %852 = getelementptr [8 x i8], ptr %9, i64 %851
  %853 = getelementptr i8, ptr %852, i64 -8
  %854 = load double, ptr %853, align 8, !tbaa !7
  %855 = fadd double %854, %850
  %856 = fsub double %854, %855
  %857 = fadd double %850, %856
  store double %857, ptr %852, align 8, !tbaa !7
  store double %855, ptr %853, align 8, !tbaa !7
  %858 = add nsw i64 %851, -1
  %859 = icmp samesign ugt i64 %851, 2
  br i1 %859, label %849, label %847, !llvm.loop !39

860:                                              ; preds = %847, %860
  %861 = phi i64 [ %848, %847 ], [ %866, %860 ]
  %862 = phi double [ 0.000000e+00, %847 ], [ %865, %860 ]
  %863 = getelementptr inbounds nuw [8 x i8], ptr %9, i64 %861
  %864 = load double, ptr %863, align 8, !tbaa !7
  %865 = fadd double %862, %864
  %866 = add nsw i64 %861, -1
  %867 = icmp samesign ugt i64 %861, 2
  br i1 %867, label %860, label %868, !llvm.loop !40

868:                                              ; preds = %626, %860, %609, %822
  %869 = phi double [ 0.000000e+00, %609 ], [ 0.000000e+00, %822 ], [ 0.000000e+00, %626 ], [ %865, %860 ]
  %870 = icmp eq i32 %312, 0
  %871 = load double, ptr %9, align 16, !tbaa !7
  br i1 %870, label %872, label %877

872:                                              ; preds = %868
  store double %871, ptr %1, align 8, !tbaa !7
  %873 = getelementptr inbounds nuw i8, ptr %9, i64 8
  %874 = load double, ptr %873, align 8, !tbaa !7
  %875 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %874, ptr %875, align 8, !tbaa !7
  %876 = getelementptr inbounds nuw i8, ptr %1, i64 16
  store double %869, ptr %876, align 8, !tbaa !7
  br label %885

877:                                              ; preds = %868
  %878 = fneg double %871
  store double %878, ptr %1, align 8, !tbaa !7
  %879 = getelementptr inbounds nuw i8, ptr %9, i64 8
  %880 = load double, ptr %879, align 8, !tbaa !7
  %881 = fneg double %880
  %882 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %881, ptr %882, align 8, !tbaa !7
  %883 = fneg double %869
  %884 = getelementptr inbounds nuw i8, ptr %1, i64 16
  store double %883, ptr %884, align 8, !tbaa !7
  br label %885

885:                                              ; preds = %872, %877, %608, %817, %687
  %886 = and i32 %313, 7
  call void @llvm.lifetime.end.p0(ptr nonnull %10) #6
  call void @llvm.lifetime.end.p0(ptr nonnull %9) #6
  call void @llvm.lifetime.end.p0(ptr nonnull %8) #6
  call void @llvm.lifetime.end.p0(ptr nonnull %7) #6
  ret i32 %886
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smax.i32(i32, i32) #1

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write)
declare void @llvm.assume(i1 noundef) #4

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.floor.f64(double) #1

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smin.i32(i32, i32) #1

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @__kernel_sin(double noundef %0, double noundef %1, i32 noundef %2) local_unnamed_addr #0 {
  %4 = bitcast double %0 to i64
  %5 = and i64 %4, 9205357638345293824
  %6 = icmp samesign ult i64 %5, 4485585228861014016
  %7 = fptosi double %0 to i32
  %8 = icmp eq i32 %7, 0
  %9 = select i1 %6, i1 %8, i1 false
  br i1 %9, label %36, label %10

10:                                               ; preds = %3
  %11 = fmul double %0, %0
  %12 = fmul double %0, %11
  %13 = fmul double %11, f0x3DE5D93A5ACFD57C
  %14 = fadd double %13, f0xBE5AE5E68A2B9CEB
  %15 = fmul double %11, %14
  %16 = fadd double %15, f0x3EC71DE357B1FE7D
  %17 = fmul double %11, %16
  %18 = fadd double %17, f0xBF2A01A019C161D5
  %19 = fmul double %11, %18
  %20 = fadd double %19, f0x3F8111111110F8A6
  %21 = icmp eq i32 %2, 0
  br i1 %21, label %22, label %27

22:                                               ; preds = %10
  %23 = fmul double %11, %20
  %24 = fadd double %23, f0xBFC5555555555549
  %25 = fmul double %12, %24
  %26 = fadd double %0, %25
  br label %36

27:                                               ; preds = %10
  %28 = fmul double %1, 5.000000e-01
  %29 = fmul double %12, %20
  %30 = fsub double %28, %29
  %31 = fmul double %11, %30
  %32 = fsub double %31, %1
  %33 = fmul double %12, f0x3FC5555555555549
  %34 = fadd double %32, %33
  %35 = fsub double %0, %34
  br label %36

36:                                               ; preds = %3, %27, %22
  %37 = phi double [ %35, %27 ], [ %26, %22 ], [ %0, %3 ]
  ret double %37
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @__kernel_tan(double noundef %0, double noundef %1, i32 noundef %2) local_unnamed_addr #0 {
  %4 = bitcast double %0 to i64
  %5 = lshr i64 %4, 32
  %6 = trunc nuw i64 %5 to i32
  %7 = and i32 %6, 2147483647
  %8 = icmp samesign ult i32 %7, 1043333120
  %9 = fptosi double %0 to i32
  %10 = icmp eq i32 %9, 0
  %11 = select i1 %8, i1 %10, i1 false
  br i1 %11, label %12, label %40

12:                                               ; preds = %3
  %13 = trunc i64 %4 to i32
  %14 = add nsw i32 %2, 1
  %15 = or i32 %14, %13
  %16 = or i32 %15, %7
  %17 = icmp eq i32 %16, 0
  br i1 %17, label %18, label %21

18:                                               ; preds = %12
  %19 = tail call double @llvm.fabs.f64(double %0)
  %20 = fdiv double 1.000000e+00, %19
  br label %117

21:                                               ; preds = %12
  %22 = icmp eq i32 %2, 1
  br i1 %22, label %117, label %23

23:                                               ; preds = %21
  %24 = fadd double %0, %1
  %25 = bitcast double %24 to i64
  %26 = and i64 %25, -4294967296
  %27 = bitcast i64 %26 to double
  %28 = fsub double %27, %0
  %29 = fsub double %1, %28
  %30 = fdiv double -1.000000e+00, %24
  %31 = bitcast double %30 to i64
  %32 = and i64 %31, -4294967296
  %33 = bitcast i64 %32 to double
  %34 = fmul double %27, %33
  %35 = fadd double %34, 1.000000e+00
  %36 = fmul double %29, %33
  %37 = fadd double %35, %36
  %38 = fmul double %30, %37
  %39 = fadd double %38, %33
  br label %117

40:                                               ; preds = %3
  %41 = icmp samesign ugt i32 %7, 1072010279
  br i1 %41, label %42, label %50

42:                                               ; preds = %40
  %43 = icmp slt i64 %4, 0
  %44 = fneg double %1
  %45 = select i1 %43, double %44, double %1
  %46 = tail call double @llvm.fabs.f64(double %0)
  %47 = fsub double f0x3FE921FB54442D18, %46
  %48 = fsub double f0x3C81A62633145C07, %45
  %49 = fadd double %47, %48
  br label %50

50:                                               ; preds = %42, %40
  %51 = phi double [ 0.000000e+00, %42 ], [ %1, %40 ]
  %52 = phi double [ %49, %42 ], [ %0, %40 ]
  %53 = fmul double %52, %52
  %54 = fmul double %53, %53
  %55 = fmul double %54, f0x3EF375CBDB605373
  %56 = fsub double f0x3F147E88A03792A6, %55
  %57 = fmul double %54, %56
  %58 = fadd double %57, f0x3F4344D8F2F26501
  %59 = fmul double %54, %58
  %60 = fadd double %59, f0x3F6D6D22C9560328
  %61 = fmul double %54, %60
  %62 = fadd double %61, f0x3F9664F48406D637
  %63 = fmul double %54, %62
  %64 = fadd double %63, f0x3FC111111110FE7A
  %65 = fmul double %54, f0x3EFB2A7074BF7AD4
  %66 = fadd double %65, f0x3F12B80F32F0A7E9
  %67 = fmul double %54, %66
  %68 = fadd double %67, f0x3F3026F71A8D1068
  %69 = fmul double %54, %68
  %70 = fadd double %69, f0x3F57DBC8FEE08315
  %71 = fmul double %54, %70
  %72 = fadd double %71, f0x3F8226E3E96E8493
  %73 = fmul double %54, %72
  %74 = fadd double %73, f0x3FABA1BA1BB341FE
  %75 = fmul double %53, %74
  %76 = fmul double %52, %53
  %77 = fadd double %64, %75
  %78 = fmul double %76, %77
  %79 = fadd double %51, %78
  %80 = fmul double %53, %79
  %81 = fadd double %51, %80
  %82 = fmul double %76, f0x3FD5555555555563
  %83 = fadd double %82, %81
  %84 = fadd double %52, %83
  br i1 %41, label %85, label %99

85:                                               ; preds = %50
  %86 = sitofp i32 %2 to double
  %87 = lshr i32 %6, 30
  %88 = and i32 %87, 2
  %89 = sub nsw i32 1, %88
  %90 = sitofp i32 %89 to double
  %91 = fmul double %84, %84
  %92 = fadd double %84, %86
  %93 = fdiv double %91, %92
  %94 = fsub double %93, %83
  %95 = fsub double %52, %94
  %96 = fmul double %95, 2.000000e+00
  %97 = fsub double %86, %96
  %98 = fmul double %97, %90
  br label %117

99:                                               ; preds = %50
  %100 = icmp eq i32 %2, 1
  br i1 %100, label %117, label %101

101:                                              ; preds = %99
  %102 = bitcast double %84 to i64
  %103 = and i64 %102, -4294967296
  %104 = bitcast i64 %103 to double
  %105 = fsub double %104, %52
  %106 = fsub double %83, %105
  %107 = fdiv double -1.000000e+00, %84
  %108 = bitcast double %107 to i64
  %109 = and i64 %108, -4294967296
  %110 = bitcast i64 %109 to double
  %111 = fmul double %104, %110
  %112 = fadd double %111, 1.000000e+00
  %113 = fmul double %106, %110
  %114 = fadd double %112, %113
  %115 = fmul double %107, %114
  %116 = fadd double %115, %110
  br label %117

117:                                              ; preds = %99, %18, %23, %21, %101, %85
  %118 = phi double [ %116, %101 ], [ %98, %85 ], [ %0, %21 ], [ %20, %18 ], [ %39, %23 ], [ %84, %99 ]
  ret double %118
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @__kernel_cosf(float noundef %0, float noundef %1) local_unnamed_addr #0 {
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp samesign ult i32 %4, 838860800
  %6 = fptosi float %0 to i32
  %7 = icmp eq i32 %6, 0
  %8 = select i1 %5, i1 %7, i1 false
  br i1 %8, label %43, label %9

9:                                                ; preds = %2
  %10 = fmul float %0, %0
  %11 = fmul float %10, f0x2D47D74E
  %12 = fsub float f0x310F74F6, %11
  %13 = fmul float %10, %12
  %14 = fadd float %13, f0xB493F27C
  %15 = fmul float %10, %14
  %16 = fadd float %15, f0x37D00D01
  %17 = fmul float %10, %16
  %18 = fadd float %17, f0xBAB60B61
  %19 = fmul float %10, %18
  %20 = fadd float %19, f0x3D2AAAAB
  %21 = fmul float %10, %20
  %22 = icmp samesign ult i32 %4, 1050253722
  br i1 %22, label %23, label %30

23:                                               ; preds = %9
  %24 = fmul float %10, 5.000000e-01
  %25 = fmul float %10, %21
  %26 = fmul float %0, %1
  %27 = fsub float %26, %25
  %28 = fadd float %24, %27
  %29 = fsub float 1.000000e+00, %28
  br label %43

30:                                               ; preds = %9
  %31 = icmp samesign ugt i32 %4, 1061683200
  %32 = add nsw i32 %4, -16777216
  %33 = bitcast i32 %32 to float
  %34 = select i1 %31, float 2.812500e-01, float %33
  %35 = fmul float %10, 5.000000e-01
  %36 = fsub float %35, %34
  %37 = fsub float 1.000000e+00, %34
  %38 = fmul float %10, %21
  %39 = fmul float %0, %1
  %40 = fsub float %39, %38
  %41 = fadd float %36, %40
  %42 = fsub float %37, %41
  br label %43

43:                                               ; preds = %2, %30, %23
  %44 = phi float [ %42, %30 ], [ %29, %23 ], [ 1.000000e+00, %2 ]
  ret float %44
}

; Function Attrs: nounwind
define dso_local range(i32 0, 8) i32 @__kernel_rem_pio2f(ptr nofree noundef readonly captures(none) %0, ptr nofree noundef writeonly captures(none) %1, i32 noundef %2, i32 noundef %3, i32 noundef %4, ptr nofree noundef readonly captures(none) %5) local_unnamed_addr #2 {
  %7 = alloca [20 x i32], align 16
  %8 = alloca [20 x float], align 16
  %9 = alloca [20 x float], align 16
  %10 = alloca [20 x float], align 16
  call void @llvm.lifetime.start.p0(ptr nonnull %7) #6
  call void @llvm.lifetime.start.p0(ptr nonnull %8) #6
  call void @llvm.lifetime.start.p0(ptr nonnull %9) #6
  call void @llvm.lifetime.start.p0(ptr nonnull %10) #6
  %11 = sext i32 %4 to i64
  %12 = getelementptr inbounds [4 x i8], ptr @init_jk.21, i64 %11
  %13 = load i32, ptr %12, align 4, !tbaa !9
  %14 = add nsw i32 %3, -1
  %15 = add nsw i32 %2, -3
  %16 = sdiv i32 %15, 8
  %17 = tail call i32 @llvm.smax.i32(i32 %16, i32 0)
  %18 = add i32 %2, -8
  %19 = shl nuw nsw i32 %17, 3
  %20 = sub i32 %18, %19
  %21 = add nsw i32 %13, %14
  %22 = icmp slt i32 %21, 0
  br i1 %22, label %46, label %23

23:                                               ; preds = %6
  %24 = sub nsw i32 %17, %14
  %25 = add i32 %13, %3
  %26 = zext i32 %25 to i64
  %27 = and i64 %26, 1
  %28 = icmp eq i32 %25, 1
  br i1 %28, label %33, label %29

29:                                               ; preds = %23
  %30 = and i64 %26, 4294967294
  br label %57

31:                                               ; preds = %77
  %32 = icmp eq i64 %27, 0
  br i1 %32, label %46, label %33

33:                                               ; preds = %31, %23
  %34 = phi i64 [ 0, %23 ], [ %81, %31 ]
  %35 = phi i32 [ %24, %23 ], [ %82, %31 ]
  %36 = trunc i32 %25 to i1
  tail call void @llvm.assume(i1 %36)
  %37 = icmp slt i32 %35, 0
  br i1 %37, label %43, label %38

38:                                               ; preds = %33
  %39 = zext nneg i32 %35 to i64
  %40 = getelementptr inbounds nuw [4 x i8], ptr %5, i64 %39
  %41 = load i32, ptr %40, align 4, !tbaa !9
  %42 = sitofp i32 %41 to float
  br label %43

43:                                               ; preds = %38, %33
  %44 = phi float [ %42, %38 ], [ 0.000000e+00, %33 ]
  %45 = getelementptr inbounds nuw [4 x i8], ptr %8, i64 %34
  store float %44, ptr %45, align 4, !tbaa !12
  br label %46

46:                                               ; preds = %43, %31, %6
  %47 = icmp sgt i32 %3, 0
  %48 = tail call i32 @llvm.smax.i32(i32 %13, i32 0)
  %49 = add nuw i32 %48, 1
  %50 = zext i32 %49 to i64
  %51 = zext i32 %3 to i64
  %52 = and i64 %51, 1
  %53 = icmp eq i32 %3, 1
  %54 = and i64 %51, 2147483646
  %55 = icmp eq i64 %52, 0
  %56 = trunc i32 %3 to i1
  br label %85

57:                                               ; preds = %77, %29
  %58 = phi i64 [ 0, %29 ], [ %81, %77 ]
  %59 = phi i32 [ %24, %29 ], [ %82, %77 ]
  %60 = phi i64 [ 0, %29 ], [ %83, %77 ]
  %61 = icmp slt i32 %59, 0
  br i1 %61, label %67, label %62

62:                                               ; preds = %57
  %63 = zext nneg i32 %59 to i64
  %64 = getelementptr inbounds nuw [4 x i8], ptr %5, i64 %63
  %65 = load i32, ptr %64, align 4, !tbaa !9
  %66 = sitofp i32 %65 to float
  br label %67

67:                                               ; preds = %57, %62
  %68 = phi float [ %66, %62 ], [ 0.000000e+00, %57 ]
  %69 = getelementptr inbounds nuw [4 x i8], ptr %8, i64 %58
  store float %68, ptr %69, align 8, !tbaa !12
  %70 = icmp slt i32 %59, -1
  br i1 %70, label %77, label %71

71:                                               ; preds = %67
  %72 = sext i32 %59 to i64
  %73 = getelementptr [4 x i8], ptr %5, i64 %72
  %74 = getelementptr i8, ptr %73, i64 4
  %75 = load i32, ptr %74, align 4, !tbaa !9
  %76 = sitofp i32 %75 to float
  br label %77

77:                                               ; preds = %71, %67
  %78 = phi float [ %76, %71 ], [ 0.000000e+00, %67 ]
  %79 = getelementptr inbounds nuw [4 x i8], ptr %8, i64 %58
  %80 = getelementptr inbounds nuw i8, ptr %79, i64 4
  store float %78, ptr %80, align 4, !tbaa !12
  %81 = add nuw nsw i64 %58, 2
  %82 = add nsw i32 %59, 2
  %83 = add i64 %60, 2
  %84 = icmp eq i64 %83, %30
  br i1 %84, label %31, label %57, !llvm.loop !41

85:                                               ; preds = %46, %143
  %86 = phi i64 [ 0, %46 ], [ %146, %143 ]
  br i1 %47, label %87, label %143

87:                                               ; preds = %85
  %88 = trunc i64 %86 to i32
  %89 = add i32 %14, %88
  br i1 %53, label %131, label %104

90:                                               ; preds = %143
  %91 = icmp sgt i32 %20, 0
  %92 = icmp eq i32 %20, 0
  %93 = sub nsw i32 8, %20
  %94 = sub nsw i32 7, %20
  %95 = icmp sgt i32 %3, 0
  %96 = sext i32 %13 to i64
  %97 = zext nneg i32 %17 to i64
  %98 = getelementptr [4 x i8], ptr %5, i64 %97
  %99 = and i64 %51, 3
  %100 = icmp ult i32 %3, 4
  %101 = and i64 %51, 2147483644
  %102 = icmp eq i64 %99, 0
  %103 = icmp ne i64 %99, 0
  br label %149

104:                                              ; preds = %87, %104
  %105 = phi i64 [ %127, %104 ], [ 0, %87 ]
  %106 = phi float [ %126, %104 ], [ 0.000000e+00, %87 ]
  %107 = phi i64 [ %128, %104 ], [ 0, %87 ]
  %108 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %105
  %109 = load float, ptr %108, align 4, !tbaa !12
  %110 = trunc nuw nsw i64 %105 to i32
  %111 = sub i32 %89, %110
  %112 = sext i32 %111 to i64
  %113 = getelementptr inbounds [4 x i8], ptr %8, i64 %112
  %114 = load float, ptr %113, align 4, !tbaa !12
  %115 = fmul float %109, %114
  %116 = fadd float %106, %115
  %117 = or disjoint i64 %105, 1
  %118 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %117
  %119 = load float, ptr %118, align 4, !tbaa !12
  %120 = trunc nuw nsw i64 %117 to i32
  %121 = sub i32 %89, %120
  %122 = sext i32 %121 to i64
  %123 = getelementptr inbounds [4 x i8], ptr %8, i64 %122
  %124 = load float, ptr %123, align 4, !tbaa !12
  %125 = fmul float %119, %124
  %126 = fadd float %116, %125
  %127 = add nuw nsw i64 %105, 2
  %128 = add i64 %107, 2
  %129 = icmp eq i64 %128, %54
  br i1 %129, label %130, label %104, !llvm.loop !42

130:                                              ; preds = %104
  br i1 %55, label %143, label %131

131:                                              ; preds = %130, %87
  %132 = phi i64 [ 0, %87 ], [ %127, %130 ]
  %133 = phi float [ 0.000000e+00, %87 ], [ %126, %130 ]
  tail call void @llvm.assume(i1 %56)
  %134 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %132
  %135 = load float, ptr %134, align 4, !tbaa !12
  %136 = trunc nuw nsw i64 %132 to i32
  %137 = sub i32 %89, %136
  %138 = sext i32 %137 to i64
  %139 = getelementptr inbounds [4 x i8], ptr %8, i64 %138
  %140 = load float, ptr %139, align 4, !tbaa !12
  %141 = fmul float %135, %140
  %142 = fadd float %133, %141
  br label %143

143:                                              ; preds = %131, %130, %85
  %144 = phi float [ 0.000000e+00, %85 ], [ %126, %130 ], [ %142, %131 ]
  %145 = getelementptr inbounds nuw [4 x i8], ptr %10, i64 %86
  store float %144, ptr %145, align 4, !tbaa !12
  %146 = add nuw nsw i64 %86, 1
  %147 = icmp eq i64 %146, %50
  br i1 %147, label %90, label %85, !llvm.loop !43

148:                                              ; preds = %461
  br label %149, !llvm.loop !44

149:                                              ; preds = %148, %90
  %150 = phi i32 [ %13, %90 ], [ %392, %148 ]
  %151 = sext i32 %150 to i64
  %152 = getelementptr inbounds [4 x i8], ptr %10, i64 %151
  %153 = load float, ptr %152, align 4, !tbaa !12
  %154 = icmp sgt i32 %150, 0
  br i1 %154, label %155, label %211

155:                                              ; preds = %149
  %156 = zext nneg i32 %150 to i64
  %157 = and i64 %156, 1
  %158 = icmp eq i32 %150, 1
  br i1 %158, label %195, label %159

159:                                              ; preds = %155
  %160 = and i64 %156, 2147483646
  br label %161

161:                                              ; preds = %161, %159
  %162 = phi i64 [ 0, %159 ], [ %189, %161 ]
  %163 = phi i64 [ %156, %159 ], [ %190, %161 ]
  %164 = phi float [ %153, %159 ], [ %188, %161 ]
  %165 = phi i64 [ 0, %159 ], [ %191, %161 ]
  %166 = fmul float %164, 3.906250e-03
  %167 = fptosi float %166 to i32
  %168 = sitofp i32 %167 to float
  %169 = fmul nnan float %168, 2.560000e+02
  %170 = fsub float %164, %169
  %171 = fptosi float %170 to i32
  %172 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %162
  store i32 %171, ptr %172, align 8, !tbaa !9
  %173 = getelementptr [4 x i8], ptr %10, i64 %163
  %174 = getelementptr i8, ptr %173, i64 -4
  %175 = load float, ptr %174, align 4, !tbaa !12
  %176 = fadd float %175, %168
  %177 = fmul float %176, 3.906250e-03
  %178 = fptosi float %177 to i32
  %179 = sitofp i32 %178 to float
  %180 = fmul nnan float %179, 2.560000e+02
  %181 = fsub float %176, %180
  %182 = fptosi float %181 to i32
  %183 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %162
  %184 = getelementptr inbounds nuw i8, ptr %183, i64 4
  store i32 %182, ptr %184, align 4, !tbaa !9
  %185 = getelementptr [4 x i8], ptr %10, i64 %163
  %186 = getelementptr i8, ptr %185, i64 -8
  %187 = load float, ptr %186, align 4, !tbaa !12
  %188 = fadd float %187, %179
  %189 = add nuw nsw i64 %162, 2
  %190 = add nsw i64 %163, -2
  %191 = add i64 %165, 2
  %192 = icmp eq i64 %191, %160
  br i1 %192, label %193, label %161, !llvm.loop !45

193:                                              ; preds = %161
  %194 = icmp eq i64 %157, 0
  br i1 %194, label %211, label %195

195:                                              ; preds = %193, %155
  %196 = phi i64 [ 0, %155 ], [ %189, %193 ]
  %197 = phi i64 [ %156, %155 ], [ %190, %193 ]
  %198 = phi float [ %153, %155 ], [ %188, %193 ]
  %199 = trunc i32 %150 to i1
  tail call void @llvm.assume(i1 %199)
  %200 = fmul float %198, 3.906250e-03
  %201 = fptosi float %200 to i32
  %202 = sitofp i32 %201 to float
  %203 = fmul nnan float %202, 2.560000e+02
  %204 = fsub float %198, %203
  %205 = fptosi float %204 to i32
  %206 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %196
  store i32 %205, ptr %206, align 4, !tbaa !9
  %207 = getelementptr [4 x i8], ptr %10, i64 %197
  %208 = getelementptr i8, ptr %207, i64 -4
  %209 = load float, ptr %208, align 4, !tbaa !12
  %210 = fadd float %209, %202
  br label %211

211:                                              ; preds = %195, %193, %149
  %212 = phi float [ %153, %149 ], [ %188, %193 ], [ %210, %195 ]
  %213 = tail call float @scalbnf(float noundef %212, i32 noundef %20) #5
  %214 = fmul float %213, 1.250000e-01
  %215 = tail call float @llvm.floor.f32(float %214)
  %216 = fmul float %215, 8.000000e+00
  %217 = fsub float %213, %216
  %218 = fptosi float %217 to i32
  %219 = sitofp i32 %218 to float
  %220 = fsub float %217, %219
  br i1 %91, label %221, label %230

221:                                              ; preds = %211
  %222 = getelementptr [4 x i8], ptr %7, i64 %151
  %223 = getelementptr i8, ptr %222, i64 -4
  %224 = load i32, ptr %223, align 4, !tbaa !9
  %225 = ashr i32 %224, %93
  %226 = add nsw i32 %225, %218
  %227 = shl i32 %225, %93
  %228 = sub nsw i32 %224, %227
  store i32 %228, ptr %223, align 4, !tbaa !9
  %229 = ashr i32 %228, %94
  br label %238

230:                                              ; preds = %211
  br i1 %92, label %231, label %236

231:                                              ; preds = %230
  %232 = getelementptr [4 x i8], ptr %7, i64 %151
  %233 = getelementptr i8, ptr %232, i64 -4
  %234 = load i32, ptr %233, align 4, !tbaa !9
  %235 = ashr i32 %234, 7
  br label %238

236:                                              ; preds = %230
  %237 = fcmp ult float %220, 5.000000e-01
  br i1 %237, label %311, label %242

238:                                              ; preds = %231, %221
  %239 = phi i32 [ %226, %221 ], [ %218, %231 ]
  %240 = phi i32 [ %229, %221 ], [ %235, %231 ]
  %241 = icmp sgt i32 %240, 0
  br i1 %241, label %242, label %311

242:                                              ; preds = %236, %238
  %243 = phi i32 [ %240, %238 ], [ 2, %236 ]
  %244 = phi i32 [ %239, %238 ], [ %218, %236 ]
  %245 = add nsw i32 %244, 1
  br i1 %154, label %246, label %294

246:                                              ; preds = %242
  %247 = zext nneg i32 %150 to i64
  %248 = and i64 %247, 1
  %249 = icmp eq i32 %150, 1
  br i1 %249, label %282, label %250

250:                                              ; preds = %246
  %251 = and i64 %247, 2147483646
  br label %252

252:                                              ; preds = %274, %250
  %253 = phi i64 [ 0, %250 ], [ %277, %274 ]
  %254 = phi i32 [ 0, %250 ], [ %276, %274 ]
  %255 = phi i64 [ 0, %250 ], [ %278, %274 ]
  %256 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %253
  %257 = load i32, ptr %256, align 8, !tbaa !9
  %258 = icmp eq i32 %254, 0
  br i1 %258, label %259, label %261

259:                                              ; preds = %252
  %260 = icmp eq i32 %257, 0
  br i1 %260, label %264, label %261

261:                                              ; preds = %252, %259
  %262 = phi i32 [ 256, %259 ], [ 255, %252 ]
  %263 = sub nsw i32 %262, %257
  store i32 %263, ptr %256, align 8, !tbaa !9
  br label %264

264:                                              ; preds = %261, %259
  %265 = phi i1 [ true, %259 ], [ false, %261 ]
  %266 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %253
  %267 = getelementptr inbounds nuw i8, ptr %266, i64 4
  %268 = load i32, ptr %267, align 4, !tbaa !9
  br i1 %265, label %269, label %271

269:                                              ; preds = %264
  %270 = icmp eq i32 %268, 0
  br i1 %270, label %274, label %271

271:                                              ; preds = %269, %264
  %272 = phi i32 [ 256, %269 ], [ 255, %264 ]
  %273 = sub nsw i32 %272, %268
  store i32 %273, ptr %267, align 4, !tbaa !9
  br label %274

274:                                              ; preds = %271, %269
  %275 = phi i1 [ true, %269 ], [ false, %271 ]
  %276 = phi i32 [ 0, %269 ], [ 1, %271 ]
  %277 = add nuw nsw i64 %253, 2
  %278 = add i64 %255, 2
  %279 = icmp eq i64 %278, %251
  br i1 %279, label %280, label %252, !llvm.loop !46

280:                                              ; preds = %274
  %281 = icmp eq i64 %248, 0
  br i1 %281, label %294, label %282

282:                                              ; preds = %280, %246
  %283 = phi i64 [ 0, %246 ], [ %277, %280 ]
  %284 = phi i32 [ 0, %246 ], [ %276, %280 ]
  %285 = trunc i32 %150 to i1
  tail call void @llvm.assume(i1 %285)
  %286 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %283
  %287 = load i32, ptr %286, align 4, !tbaa !9
  %288 = icmp eq i32 %284, 0
  br i1 %288, label %289, label %291

289:                                              ; preds = %282
  %290 = icmp eq i32 %287, 0
  br i1 %290, label %294, label %291

291:                                              ; preds = %289, %282
  %292 = phi i32 [ 256, %289 ], [ 255, %282 ]
  %293 = sub nsw i32 %292, %287
  store i32 %293, ptr %286, align 4, !tbaa !9
  br label %294

294:                                              ; preds = %280, %291, %289, %242
  %295 = phi i1 [ true, %242 ], [ %275, %280 ], [ true, %289 ], [ false, %291 ]
  br i1 %91, label %296, label %304

296:                                              ; preds = %294
  switch i32 %20, label %304 [
    i32 1, label %298
    i32 2, label %297
  ]

297:                                              ; preds = %296
  br label %298

298:                                              ; preds = %296, %297
  %299 = phi i32 [ 63, %297 ], [ 127, %296 ]
  %300 = getelementptr [4 x i8], ptr %7, i64 %151
  %301 = getelementptr i8, ptr %300, i64 -4
  %302 = load i32, ptr %301, align 4, !tbaa !9
  %303 = and i32 %302, %299
  store i32 %303, ptr %301, align 4, !tbaa !9
  br label %304

304:                                              ; preds = %298, %296, %294
  %305 = icmp eq i32 %243, 2
  br i1 %305, label %306, label %311

306:                                              ; preds = %304
  %307 = fsub float 1.000000e+00, %220
  br i1 %295, label %311, label %308

308:                                              ; preds = %306
  %309 = tail call float @scalbnf(float noundef 1.000000e+00, i32 noundef %20) #5
  %310 = fsub float %307, %309
  br label %311

311:                                              ; preds = %236, %304, %308, %306, %238
  %312 = phi i32 [ 2, %308 ], [ 2, %306 ], [ %243, %304 ], [ %240, %238 ], [ 0, %236 ]
  %313 = phi i32 [ %245, %308 ], [ %245, %306 ], [ %245, %304 ], [ %239, %238 ], [ %218, %236 ]
  %314 = phi float [ %310, %308 ], [ %307, %306 ], [ %220, %304 ], [ %220, %238 ], [ %220, %236 ]
  %315 = fcmp oeq float %314, 0.000000e+00
  br i1 %315, label %316, label %473

316:                                              ; preds = %311
  %317 = icmp sgt i32 %150, %13
  br i1 %317, label %318, label %382

318:                                              ; preds = %316
  %319 = sub nsw i64 %151, %96
  %320 = and i64 %319, 7
  %321 = sub nsw i64 %96, %151
  %322 = icmp ugt i64 %321, -8
  br i1 %322, label %365, label %323

323:                                              ; preds = %318
  %324 = and i64 %319, -8
  br label %325

325:                                              ; preds = %325, %323
  %326 = phi i64 [ %151, %323 ], [ %357, %325 ]
  %327 = phi i32 [ 0, %323 ], [ %360, %325 ]
  %328 = phi i64 [ 0, %323 ], [ %361, %325 ]
  %329 = getelementptr [4 x i8], ptr %7, i64 %326
  %330 = getelementptr i8, ptr %329, i64 -4
  %331 = load i32, ptr %330, align 4, !tbaa !9
  %332 = or i32 %331, %327
  %333 = getelementptr [4 x i8], ptr %7, i64 %326
  %334 = getelementptr i8, ptr %333, i64 -8
  %335 = load i32, ptr %334, align 4, !tbaa !9
  %336 = or i32 %335, %332
  %337 = getelementptr [4 x i8], ptr %7, i64 %326
  %338 = getelementptr i8, ptr %337, i64 -12
  %339 = load i32, ptr %338, align 4, !tbaa !9
  %340 = or i32 %339, %336
  %341 = getelementptr [4 x i8], ptr %7, i64 %326
  %342 = getelementptr i8, ptr %341, i64 -16
  %343 = load i32, ptr %342, align 4, !tbaa !9
  %344 = or i32 %343, %340
  %345 = getelementptr [4 x i8], ptr %7, i64 %326
  %346 = getelementptr i8, ptr %345, i64 -20
  %347 = load i32, ptr %346, align 4, !tbaa !9
  %348 = or i32 %347, %344
  %349 = getelementptr [4 x i8], ptr %7, i64 %326
  %350 = getelementptr i8, ptr %349, i64 -24
  %351 = load i32, ptr %350, align 4, !tbaa !9
  %352 = or i32 %351, %348
  %353 = getelementptr [4 x i8], ptr %7, i64 %326
  %354 = getelementptr i8, ptr %353, i64 -28
  %355 = load i32, ptr %354, align 4, !tbaa !9
  %356 = or i32 %355, %352
  %357 = add nsw i64 %326, -8
  %358 = getelementptr inbounds [4 x i8], ptr %7, i64 %357
  %359 = load i32, ptr %358, align 4, !tbaa !9
  %360 = or i32 %359, %356
  %361 = add i64 %328, 8
  %362 = icmp eq i64 %361, %324
  br i1 %362, label %363, label %325, !llvm.loop !47

363:                                              ; preds = %325
  %364 = icmp eq i64 %320, 0
  br i1 %364, label %379, label %365

365:                                              ; preds = %363, %318
  %366 = phi i64 [ %151, %318 ], [ %357, %363 ]
  %367 = phi i32 [ 0, %318 ], [ %360, %363 ]
  %368 = icmp ne i64 %320, 0
  tail call void @llvm.assume(i1 %368)
  br label %369

369:                                              ; preds = %369, %365
  %370 = phi i64 [ %373, %369 ], [ %366, %365 ]
  %371 = phi i32 [ %376, %369 ], [ %367, %365 ]
  %372 = phi i64 [ %377, %369 ], [ 0, %365 ]
  %373 = add nsw i64 %370, -1
  %374 = getelementptr inbounds [4 x i8], ptr %7, i64 %373
  %375 = load i32, ptr %374, align 4, !tbaa !9
  %376 = or i32 %375, %371
  %377 = add i64 %372, 1
  %378 = icmp eq i64 %377, %320
  br i1 %378, label %379, label %369, !llvm.loop !48

379:                                              ; preds = %369, %363
  %380 = phi i32 [ %360, %363 ], [ %376, %369 ]
  %381 = icmp eq i32 %380, 0
  br i1 %381, label %382, label %465

382:                                              ; preds = %316, %379
  br label %383

383:                                              ; preds = %382, %383
  %384 = phi i64 [ %389, %383 ], [ 1, %382 ]
  %385 = sub nsw i64 %96, %384
  %386 = getelementptr inbounds [4 x i8], ptr %7, i64 %385
  %387 = load i32, ptr %386, align 4, !tbaa !9
  %388 = icmp eq i32 %387, 0
  %389 = add nuw nsw i64 %384, 1
  br i1 %388, label %383, label %390, !llvm.loop !49

390:                                              ; preds = %383
  %391 = trunc nuw nsw i64 %384 to i32
  %392 = add nsw i32 %150, %391
  %393 = sext i32 %392 to i64
  br label %394

394:                                              ; preds = %390, %461
  %395 = phi i64 [ %151, %390 ], [ %396, %461 ]
  %396 = add nsw i64 %395, 1
  %397 = getelementptr [4 x i8], ptr %98, i64 %396
  %398 = load i32, ptr %397, align 4, !tbaa !9
  %399 = sitofp i32 %398 to float
  %400 = trunc nsw i64 %395 to i32
  %401 = add i32 %3, %400
  %402 = sext i32 %401 to i64
  %403 = getelementptr inbounds [4 x i8], ptr %8, i64 %402
  store float %399, ptr %403, align 4, !tbaa !12
  br i1 %95, label %404, label %461

404:                                              ; preds = %394
  br i1 %100, label %444, label %405

405:                                              ; preds = %404, %405
  %406 = phi i64 [ %440, %405 ], [ 0, %404 ]
  %407 = phi float [ %439, %405 ], [ 0.000000e+00, %404 ]
  %408 = phi i64 [ %441, %405 ], [ 0, %404 ]
  %409 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %406
  %410 = load float, ptr %409, align 4, !tbaa !12
  %411 = sub nsw i64 %402, %406
  %412 = getelementptr inbounds [4 x i8], ptr %8, i64 %411
  %413 = load float, ptr %412, align 4, !tbaa !12
  %414 = fmul float %410, %413
  %415 = fadd float %407, %414
  %416 = or disjoint i64 %406, 1
  %417 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %416
  %418 = load float, ptr %417, align 4, !tbaa !12
  %419 = sub nsw i64 %402, %416
  %420 = getelementptr inbounds [4 x i8], ptr %8, i64 %419
  %421 = load float, ptr %420, align 4, !tbaa !12
  %422 = fmul float %418, %421
  %423 = fadd float %415, %422
  %424 = or disjoint i64 %406, 2
  %425 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %424
  %426 = load float, ptr %425, align 4, !tbaa !12
  %427 = sub nsw i64 %402, %424
  %428 = getelementptr inbounds [4 x i8], ptr %8, i64 %427
  %429 = load float, ptr %428, align 4, !tbaa !12
  %430 = fmul float %426, %429
  %431 = fadd float %423, %430
  %432 = or disjoint i64 %406, 3
  %433 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %432
  %434 = load float, ptr %433, align 4, !tbaa !12
  %435 = sub nsw i64 %402, %432
  %436 = getelementptr inbounds [4 x i8], ptr %8, i64 %435
  %437 = load float, ptr %436, align 4, !tbaa !12
  %438 = fmul float %434, %437
  %439 = fadd float %431, %438
  %440 = add nuw nsw i64 %406, 4
  %441 = add i64 %408, 4
  %442 = icmp eq i64 %441, %101
  br i1 %442, label %443, label %405, !llvm.loop !50

443:                                              ; preds = %405
  br i1 %102, label %461, label %444

444:                                              ; preds = %443, %404
  %445 = phi i64 [ 0, %404 ], [ %440, %443 ]
  %446 = phi float [ 0.000000e+00, %404 ], [ %439, %443 ]
  tail call void @llvm.assume(i1 %103)
  br label %447

447:                                              ; preds = %447, %444
  %448 = phi i64 [ %458, %447 ], [ %445, %444 ]
  %449 = phi float [ %457, %447 ], [ %446, %444 ]
  %450 = phi i64 [ %459, %447 ], [ 0, %444 ]
  %451 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %448
  %452 = load float, ptr %451, align 4, !tbaa !12
  %453 = sub nsw i64 %402, %448
  %454 = getelementptr inbounds [4 x i8], ptr %8, i64 %453
  %455 = load float, ptr %454, align 4, !tbaa !12
  %456 = fmul float %452, %455
  %457 = fadd float %449, %456
  %458 = add nuw nsw i64 %448, 1
  %459 = add i64 %450, 1
  %460 = icmp eq i64 %459, %99
  br i1 %460, label %461, label %447, !llvm.loop !51

461:                                              ; preds = %443, %447, %394
  %462 = phi float [ 0.000000e+00, %394 ], [ %439, %443 ], [ %457, %447 ]
  %463 = getelementptr inbounds [4 x i8], ptr %10, i64 %396
  store float %462, ptr %463, align 4, !tbaa !12
  %464 = icmp slt i64 %396, %393
  br i1 %464, label %394, label %148, !llvm.loop !44

465:                                              ; preds = %379, %465
  %466 = phi i64 [ %469, %465 ], [ %151, %379 ]
  %467 = phi i32 [ %468, %465 ], [ %20, %379 ]
  %468 = add nsw i32 %467, -8
  %469 = add nsw i64 %466, -1
  %470 = getelementptr inbounds [4 x i8], ptr %7, i64 %469
  %471 = load i32, ptr %470, align 4, !tbaa !9
  %472 = icmp eq i32 %471, 0
  br i1 %472, label %465, label %492, !llvm.loop !52

473:                                              ; preds = %311
  %474 = sub nsw i32 0, %20
  %475 = tail call float @scalbnf(float noundef %314, i32 noundef %474) #5
  %476 = fcmp ult float %475, 2.560000e+02
  br i1 %476, label %489, label %477

477:                                              ; preds = %473
  %478 = fmul nnan float %475, 3.906250e-03
  %479 = fptosi float %478 to i32
  %480 = sitofp i32 %479 to float
  %481 = fmul nnan float %480, 2.560000e+02
  %482 = fsub float %475, %481
  %483 = fptosi float %482 to i32
  %484 = getelementptr inbounds [4 x i8], ptr %7, i64 %151
  store i32 %483, ptr %484, align 4, !tbaa !9
  %485 = add nsw i32 %150, 1
  %486 = add nsw i32 %20, 8
  %487 = sext i32 %485 to i64
  %488 = getelementptr inbounds [4 x i8], ptr %7, i64 %487
  store i32 %479, ptr %488, align 4, !tbaa !9
  br label %494

489:                                              ; preds = %473
  %490 = fptosi float %475 to i32
  %491 = getelementptr inbounds [4 x i8], ptr %7, i64 %151
  store i32 %490, ptr %491, align 4, !tbaa !9
  br label %494

492:                                              ; preds = %465
  %493 = trunc nsw i64 %469 to i32
  br label %494

494:                                              ; preds = %492, %477, %489
  %495 = phi i32 [ %150, %489 ], [ %485, %477 ], [ %493, %492 ]
  %496 = phi i32 [ %20, %489 ], [ %486, %477 ], [ %468, %492 ]
  %497 = tail call float @scalbnf(float noundef 1.000000e+00, i32 noundef %496) #5
  %498 = icmp sgt i32 %495, -1
  br i1 %498, label %499, label %609

499:                                              ; preds = %494
  %500 = zext nneg i32 %495 to i64
  %501 = and i64 %500, 1
  %502 = icmp eq i64 %501, 0
  br i1 %502, label %503, label %511

503:                                              ; preds = %499
  %504 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %500
  %505 = load i32, ptr %504, align 4, !tbaa !9
  %506 = sitofp i32 %505 to float
  %507 = fmul float %497, %506
  %508 = getelementptr inbounds nuw [4 x i8], ptr %10, i64 %500
  store float %507, ptr %508, align 4, !tbaa !12
  %509 = fmul float %497, 3.906250e-03
  %510 = add nsw i64 %500, -1
  br label %511

511:                                              ; preds = %503, %499
  %512 = phi i64 [ %500, %499 ], [ %510, %503 ]
  %513 = phi float [ %497, %499 ], [ %509, %503 ]
  %514 = icmp eq i32 %495, 0
  br i1 %514, label %515, label %517

515:                                              ; preds = %517, %511
  %516 = zext nneg i32 %495 to i64
  br label %535

517:                                              ; preds = %511, %517
  %518 = phi i64 [ %533, %517 ], [ %512, %511 ]
  %519 = phi float [ %532, %517 ], [ %513, %511 ]
  %520 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %518
  %521 = load i32, ptr %520, align 4, !tbaa !9
  %522 = sitofp i32 %521 to float
  %523 = fmul float %519, %522
  %524 = getelementptr inbounds nuw [4 x i8], ptr %10, i64 %518
  store float %523, ptr %524, align 4, !tbaa !12
  %525 = fmul float %519, 3.906250e-03
  %526 = add nsw i64 %518, -1
  %527 = getelementptr inbounds nuw [4 x i8], ptr %7, i64 %526
  %528 = load i32, ptr %527, align 4, !tbaa !9
  %529 = sitofp i32 %528 to float
  %530 = fmul float %525, %529
  %531 = getelementptr inbounds nuw [4 x i8], ptr %10, i64 %526
  store float %530, ptr %531, align 4, !tbaa !12
  %532 = fmul float %525, 3.906250e-03
  %533 = add nsw i64 %518, -2
  %534 = icmp eq i64 %526, 0
  br i1 %534, label %515, label %517, !llvm.loop !53

535:                                              ; preds = %515, %603
  %536 = phi i64 [ %516, %515 ], [ %607, %603 ]
  %537 = trunc i64 %536 to i32
  %538 = sub i32 %495, %537
  %539 = freeze i32 %538
  %540 = tail call i32 @llvm.smin.i32(i32 %13, i32 %539)
  %541 = icmp slt i32 %540, 0
  br i1 %541, label %603, label %542

542:                                              ; preds = %535
  %543 = add nuw i32 %540, 1
  %544 = zext i32 %543 to i64
  %545 = getelementptr [4 x i8], ptr %10, i64 %536
  %546 = and i64 %544, 3
  %547 = icmp ult i32 %540, 3
  br i1 %547, label %586, label %548

548:                                              ; preds = %542
  %549 = and i64 %544, 4294967292
  br label %550

550:                                              ; preds = %550, %548
  %551 = phi i64 [ 0, %548 ], [ %581, %550 ]
  %552 = phi float [ 0.000000e+00, %548 ], [ %580, %550 ]
  %553 = phi i64 [ 0, %548 ], [ %582, %550 ]
  %554 = getelementptr inbounds nuw [4 x i8], ptr @PIo2.22, i64 %551
  %555 = load float, ptr %554, align 16, !tbaa !12
  %556 = getelementptr [4 x i8], ptr %545, i64 %551
  %557 = load float, ptr %556, align 4, !tbaa !12
  %558 = fmul float %555, %557
  %559 = fadd float %552, %558
  %560 = or disjoint i64 %551, 1
  %561 = getelementptr inbounds nuw [4 x i8], ptr @PIo2.22, i64 %560
  %562 = load float, ptr %561, align 4, !tbaa !12
  %563 = getelementptr [4 x i8], ptr %545, i64 %560
  %564 = load float, ptr %563, align 4, !tbaa !12
  %565 = fmul float %562, %564
  %566 = fadd float %559, %565
  %567 = or disjoint i64 %551, 2
  %568 = getelementptr inbounds nuw [4 x i8], ptr @PIo2.22, i64 %567
  %569 = load float, ptr %568, align 8, !tbaa !12
  %570 = getelementptr [4 x i8], ptr %545, i64 %567
  %571 = load float, ptr %570, align 4, !tbaa !12
  %572 = fmul float %569, %571
  %573 = fadd float %566, %572
  %574 = or disjoint i64 %551, 3
  %575 = getelementptr inbounds nuw [4 x i8], ptr @PIo2.22, i64 %574
  %576 = load float, ptr %575, align 4, !tbaa !12
  %577 = getelementptr [4 x i8], ptr %545, i64 %574
  %578 = load float, ptr %577, align 4, !tbaa !12
  %579 = fmul float %576, %578
  %580 = fadd float %573, %579
  %581 = add nuw nsw i64 %551, 4
  %582 = add i64 %553, 4
  %583 = icmp eq i64 %582, %549
  br i1 %583, label %584, label %550, !llvm.loop !54

584:                                              ; preds = %550
  %585 = icmp eq i64 %546, 0
  br i1 %585, label %603, label %586

586:                                              ; preds = %584, %542
  %587 = phi i64 [ 0, %542 ], [ %581, %584 ]
  %588 = phi float [ 0.000000e+00, %542 ], [ %580, %584 ]
  %589 = icmp ne i64 %546, 0
  tail call void @llvm.assume(i1 %589)
  br label %590

590:                                              ; preds = %590, %586
  %591 = phi i64 [ %587, %586 ], [ %600, %590 ]
  %592 = phi float [ %588, %586 ], [ %599, %590 ]
  %593 = phi i64 [ 0, %586 ], [ %601, %590 ]
  %594 = getelementptr inbounds nuw [4 x i8], ptr @PIo2.22, i64 %591
  %595 = load float, ptr %594, align 4, !tbaa !12
  %596 = getelementptr [4 x i8], ptr %545, i64 %591
  %597 = load float, ptr %596, align 4, !tbaa !12
  %598 = fmul float %595, %597
  %599 = fadd float %592, %598
  %600 = add nuw nsw i64 %591, 1
  %601 = add i64 %593, 1
  %602 = icmp eq i64 %601, %546
  br i1 %602, label %603, label %590, !llvm.loop !55

603:                                              ; preds = %584, %590, %535
  %604 = phi float [ 0.000000e+00, %535 ], [ %580, %584 ], [ %599, %590 ]
  %605 = sext i32 %539 to i64
  %606 = getelementptr inbounds [4 x i8], ptr %9, i64 %605
  store float %604, ptr %606, align 4, !tbaa !12
  %607 = add nsw i64 %536, -1
  %608 = icmp sgt i64 %536, 0
  br i1 %608, label %535, label %609, !llvm.loop !56

609:                                              ; preds = %603, %494
  switch i32 %4, label %886 [
    i32 0, label %631
    i32 1, label %693
    i32 2, label %693
    i32 3, label %610
  ]

610:                                              ; preds = %609
  %611 = icmp sgt i32 %495, 0
  br i1 %611, label %612, label %869

612:                                              ; preds = %610
  %613 = zext nneg i32 %495 to i64
  %614 = shl nuw nsw i64 %613, 2
  %615 = getelementptr i8, ptr %9, i64 %614
  %616 = load float, ptr %615, align 4
  %617 = and i64 %613, 1
  %618 = icmp eq i64 %617, 0
  br i1 %618, label %627, label %619

619:                                              ; preds = %612
  %620 = getelementptr [4 x i8], ptr %9, i64 %613
  %621 = getelementptr i8, ptr %620, i64 -4
  %622 = load float, ptr %621, align 4, !tbaa !12
  %623 = fadd float %622, %616
  %624 = fsub float %622, %623
  %625 = fadd float %616, %624
  store float %625, ptr %620, align 4, !tbaa !12
  store float %623, ptr %621, align 4, !tbaa !12
  %626 = add nsw i64 %613, -1
  br label %627

627:                                              ; preds = %619, %612
  %628 = phi float [ %616, %612 ], [ %623, %619 ]
  %629 = phi i64 [ %613, %612 ], [ %626, %619 ]
  %630 = icmp eq i32 %495, 1
  br i1 %630, label %869, label %830

631:                                              ; preds = %609
  br i1 %498, label %632, label %688

632:                                              ; preds = %631
  %633 = zext nneg i32 %495 to i64
  %634 = add nuw nsw i64 %633, 1
  %635 = and i64 %634, 7
  %636 = icmp eq i64 %635, 0
  br i1 %636, label %647, label %637

637:                                              ; preds = %632, %637
  %638 = phi i64 [ %644, %637 ], [ %633, %632 ]
  %639 = phi float [ %643, %637 ], [ 0.000000e+00, %632 ]
  %640 = phi i64 [ %645, %637 ], [ 0, %632 ]
  %641 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %638
  %642 = load float, ptr %641, align 4, !tbaa !12
  %643 = fadd float %639, %642
  %644 = add nsw i64 %638, -1
  %645 = add i64 %640, 1
  %646 = icmp eq i64 %645, %635
  br i1 %646, label %647, label %637, !llvm.loop !57

647:                                              ; preds = %637, %632
  %648 = phi float [ poison, %632 ], [ %643, %637 ]
  %649 = phi i64 [ %633, %632 ], [ %644, %637 ]
  %650 = phi float [ 0.000000e+00, %632 ], [ %643, %637 ]
  %651 = icmp ult i32 %495, 7
  br i1 %651, label %688, label %652

652:                                              ; preds = %647, %652
  %653 = phi i64 [ %686, %652 ], [ %649, %647 ]
  %654 = phi float [ %685, %652 ], [ %650, %647 ]
  %655 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %653
  %656 = load float, ptr %655, align 4, !tbaa !12
  %657 = fadd float %654, %656
  %658 = getelementptr [4 x i8], ptr %9, i64 %653
  %659 = getelementptr i8, ptr %658, i64 -4
  %660 = load float, ptr %659, align 4, !tbaa !12
  %661 = fadd float %657, %660
  %662 = getelementptr [4 x i8], ptr %9, i64 %653
  %663 = getelementptr i8, ptr %662, i64 -8
  %664 = load float, ptr %663, align 4, !tbaa !12
  %665 = fadd float %661, %664
  %666 = getelementptr [4 x i8], ptr %9, i64 %653
  %667 = getelementptr i8, ptr %666, i64 -12
  %668 = load float, ptr %667, align 4, !tbaa !12
  %669 = fadd float %665, %668
  %670 = getelementptr [4 x i8], ptr %9, i64 %653
  %671 = getelementptr i8, ptr %670, i64 -16
  %672 = load float, ptr %671, align 4, !tbaa !12
  %673 = fadd float %669, %672
  %674 = getelementptr [4 x i8], ptr %9, i64 %653
  %675 = getelementptr i8, ptr %674, i64 -20
  %676 = load float, ptr %675, align 4, !tbaa !12
  %677 = fadd float %673, %676
  %678 = getelementptr [4 x i8], ptr %9, i64 %653
  %679 = getelementptr i8, ptr %678, i64 -24
  %680 = load float, ptr %679, align 4, !tbaa !12
  %681 = fadd float %677, %680
  %682 = add nsw i64 %653, -7
  %683 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %682
  %684 = load float, ptr %683, align 4, !tbaa !12
  %685 = fadd float %681, %684
  %686 = add nsw i64 %653, -8
  %687 = icmp eq i64 %682, 0
  br i1 %687, label %688, label %652, !llvm.loop !58

688:                                              ; preds = %647, %652, %631
  %689 = phi float [ 0.000000e+00, %631 ], [ %648, %647 ], [ %685, %652 ]
  %690 = icmp eq i32 %312, 0
  %691 = fneg float %689
  %692 = select i1 %690, float %689, float %691
  store float %692, ptr %1, align 4, !tbaa !12
  br label %886

693:                                              ; preds = %609, %609
  br i1 %498, label %694, label %750

694:                                              ; preds = %693
  %695 = zext nneg i32 %495 to i64
  %696 = add nuw nsw i64 %695, 1
  %697 = and i64 %696, 7
  %698 = icmp eq i64 %697, 0
  br i1 %698, label %709, label %699

699:                                              ; preds = %694, %699
  %700 = phi i64 [ %706, %699 ], [ %695, %694 ]
  %701 = phi float [ %705, %699 ], [ 0.000000e+00, %694 ]
  %702 = phi i64 [ %707, %699 ], [ 0, %694 ]
  %703 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %700
  %704 = load float, ptr %703, align 4, !tbaa !12
  %705 = fadd float %701, %704
  %706 = add nsw i64 %700, -1
  %707 = add i64 %702, 1
  %708 = icmp eq i64 %707, %697
  br i1 %708, label %709, label %699, !llvm.loop !59

709:                                              ; preds = %699, %694
  %710 = phi float [ poison, %694 ], [ %705, %699 ]
  %711 = phi i64 [ %695, %694 ], [ %706, %699 ]
  %712 = phi float [ 0.000000e+00, %694 ], [ %705, %699 ]
  %713 = icmp ult i32 %495, 7
  br i1 %713, label %750, label %714

714:                                              ; preds = %709, %714
  %715 = phi i64 [ %748, %714 ], [ %711, %709 ]
  %716 = phi float [ %747, %714 ], [ %712, %709 ]
  %717 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %715
  %718 = load float, ptr %717, align 4, !tbaa !12
  %719 = fadd float %716, %718
  %720 = getelementptr [4 x i8], ptr %9, i64 %715
  %721 = getelementptr i8, ptr %720, i64 -4
  %722 = load float, ptr %721, align 4, !tbaa !12
  %723 = fadd float %719, %722
  %724 = getelementptr [4 x i8], ptr %9, i64 %715
  %725 = getelementptr i8, ptr %724, i64 -8
  %726 = load float, ptr %725, align 4, !tbaa !12
  %727 = fadd float %723, %726
  %728 = getelementptr [4 x i8], ptr %9, i64 %715
  %729 = getelementptr i8, ptr %728, i64 -12
  %730 = load float, ptr %729, align 4, !tbaa !12
  %731 = fadd float %727, %730
  %732 = getelementptr [4 x i8], ptr %9, i64 %715
  %733 = getelementptr i8, ptr %732, i64 -16
  %734 = load float, ptr %733, align 4, !tbaa !12
  %735 = fadd float %731, %734
  %736 = getelementptr [4 x i8], ptr %9, i64 %715
  %737 = getelementptr i8, ptr %736, i64 -20
  %738 = load float, ptr %737, align 4, !tbaa !12
  %739 = fadd float %735, %738
  %740 = getelementptr [4 x i8], ptr %9, i64 %715
  %741 = getelementptr i8, ptr %740, i64 -24
  %742 = load float, ptr %741, align 4, !tbaa !12
  %743 = fadd float %739, %742
  %744 = add nsw i64 %715, -7
  %745 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %744
  %746 = load float, ptr %745, align 4, !tbaa !12
  %747 = fadd float %743, %746
  %748 = add nsw i64 %715, -8
  %749 = icmp eq i64 %744, 0
  br i1 %749, label %750, label %714, !llvm.loop !60

750:                                              ; preds = %709, %714, %693
  %751 = phi float [ 0.000000e+00, %693 ], [ %710, %709 ], [ %747, %714 ]
  %752 = icmp eq i32 %312, 0
  %753 = fneg float %751
  %754 = select i1 %752, float %751, float %753
  store float %754, ptr %1, align 4, !tbaa !12
  %755 = load float, ptr %9, align 16, !tbaa !12
  %756 = fsub float %755, %751
  %757 = icmp slt i32 %495, 1
  br i1 %757, label %818, label %758

758:                                              ; preds = %750
  %759 = zext nneg i32 %495 to i64
  %760 = and i64 %759, 7
  %761 = icmp ult i32 %495, 8
  br i1 %761, label %804, label %762

762:                                              ; preds = %758
  %763 = and i64 %759, 2147483640
  br label %764

764:                                              ; preds = %764, %762
  %765 = phi i64 [ 1, %762 ], [ %799, %764 ]
  %766 = phi float [ %756, %762 ], [ %798, %764 ]
  %767 = phi i64 [ 0, %762 ], [ %800, %764 ]
  %768 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %765
  %769 = load float, ptr %768, align 4, !tbaa !12
  %770 = fadd float %766, %769
  %771 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %765
  %772 = getelementptr inbounds nuw i8, ptr %771, i64 4
  %773 = load float, ptr %772, align 4, !tbaa !12
  %774 = fadd float %770, %773
  %775 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %765
  %776 = getelementptr inbounds nuw i8, ptr %775, i64 8
  %777 = load float, ptr %776, align 4, !tbaa !12
  %778 = fadd float %774, %777
  %779 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %765
  %780 = getelementptr inbounds nuw i8, ptr %779, i64 12
  %781 = load float, ptr %780, align 4, !tbaa !12
  %782 = fadd float %778, %781
  %783 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %765
  %784 = getelementptr inbounds nuw i8, ptr %783, i64 16
  %785 = load float, ptr %784, align 4, !tbaa !12
  %786 = fadd float %782, %785
  %787 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %765
  %788 = getelementptr inbounds nuw i8, ptr %787, i64 20
  %789 = load float, ptr %788, align 4, !tbaa !12
  %790 = fadd float %786, %789
  %791 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %765
  %792 = getelementptr inbounds nuw i8, ptr %791, i64 24
  %793 = load float, ptr %792, align 4, !tbaa !12
  %794 = fadd float %790, %793
  %795 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %765
  %796 = getelementptr inbounds nuw i8, ptr %795, i64 28
  %797 = load float, ptr %796, align 4, !tbaa !12
  %798 = fadd float %794, %797
  %799 = add nuw nsw i64 %765, 8
  %800 = add i64 %767, 8
  %801 = icmp eq i64 %800, %763
  br i1 %801, label %802, label %764, !llvm.loop !61

802:                                              ; preds = %764
  %803 = icmp eq i64 %760, 0
  br i1 %803, label %818, label %804

804:                                              ; preds = %802, %758
  %805 = phi i64 [ 1, %758 ], [ %799, %802 ]
  %806 = phi float [ %756, %758 ], [ %798, %802 ]
  %807 = icmp ne i64 %760, 0
  tail call void @llvm.assume(i1 %807)
  br label %808

808:                                              ; preds = %808, %804
  %809 = phi i64 [ %805, %804 ], [ %815, %808 ]
  %810 = phi float [ %806, %804 ], [ %814, %808 ]
  %811 = phi i64 [ 0, %804 ], [ %816, %808 ]
  %812 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %809
  %813 = load float, ptr %812, align 4, !tbaa !12
  %814 = fadd float %810, %813
  %815 = add nuw nsw i64 %809, 1
  %816 = add i64 %811, 1
  %817 = icmp eq i64 %816, %760
  br i1 %817, label %818, label %808, !llvm.loop !62

818:                                              ; preds = %802, %808, %750
  %819 = phi float [ %756, %750 ], [ %798, %802 ], [ %814, %808 ]
  %820 = fneg float %819
  %821 = select i1 %752, float %819, float %820
  %822 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %821, ptr %822, align 4, !tbaa !12
  br label %886

823:                                              ; preds = %830
  %824 = icmp eq i32 %495, 1
  br i1 %824, label %869, label %825

825:                                              ; preds = %823
  %826 = zext nneg i32 %495 to i64
  %827 = shl nuw nsw i64 %613, 2
  %828 = getelementptr i8, ptr %9, i64 %827
  %829 = load float, ptr %828, align 4
  br label %850

830:                                              ; preds = %627, %830
  %831 = phi float [ %843, %830 ], [ %628, %627 ]
  %832 = phi i64 [ %846, %830 ], [ %629, %627 ]
  %833 = getelementptr [4 x i8], ptr %9, i64 %832
  %834 = getelementptr i8, ptr %833, i64 -4
  %835 = load float, ptr %834, align 4, !tbaa !12
  %836 = fadd float %835, %831
  %837 = fsub float %835, %836
  %838 = fadd float %831, %837
  store float %838, ptr %833, align 4, !tbaa !12
  store float %836, ptr %834, align 4, !tbaa !12
  %839 = getelementptr [4 x i8], ptr %9, i64 %832
  %840 = getelementptr i8, ptr %839, i64 -4
  %841 = getelementptr i8, ptr %839, i64 -8
  %842 = load float, ptr %841, align 4, !tbaa !12
  %843 = fadd float %842, %836
  %844 = fsub float %842, %843
  %845 = fadd float %836, %844
  store float %845, ptr %840, align 4, !tbaa !12
  store float %843, ptr %841, align 4, !tbaa !12
  %846 = add nsw i64 %832, -2
  %847 = icmp sgt i64 %832, 2
  br i1 %847, label %830, label %823, !llvm.loop !63

848:                                              ; preds = %850
  %849 = zext nneg i32 %495 to i64
  br label %861

850:                                              ; preds = %825, %850
  %851 = phi float [ %829, %825 ], [ %856, %850 ]
  %852 = phi i64 [ %826, %825 ], [ %859, %850 ]
  %853 = getelementptr [4 x i8], ptr %9, i64 %852
  %854 = getelementptr i8, ptr %853, i64 -4
  %855 = load float, ptr %854, align 4, !tbaa !12
  %856 = fadd float %855, %851
  %857 = fsub float %855, %856
  %858 = fadd float %851, %857
  store float %858, ptr %853, align 4, !tbaa !12
  store float %856, ptr %854, align 4, !tbaa !12
  %859 = add nsw i64 %852, -1
  %860 = icmp samesign ugt i64 %852, 2
  br i1 %860, label %850, label %848, !llvm.loop !64

861:                                              ; preds = %848, %861
  %862 = phi i64 [ %849, %848 ], [ %867, %861 ]
  %863 = phi float [ 0.000000e+00, %848 ], [ %866, %861 ]
  %864 = getelementptr inbounds nuw [4 x i8], ptr %9, i64 %862
  %865 = load float, ptr %864, align 4, !tbaa !12
  %866 = fadd float %863, %865
  %867 = add nsw i64 %862, -1
  %868 = icmp samesign ugt i64 %862, 2
  br i1 %868, label %861, label %869, !llvm.loop !65

869:                                              ; preds = %627, %861, %610, %823
  %870 = phi float [ 0.000000e+00, %610 ], [ 0.000000e+00, %823 ], [ 0.000000e+00, %627 ], [ %866, %861 ]
  %871 = icmp eq i32 %312, 0
  %872 = load float, ptr %9, align 16, !tbaa !12
  br i1 %871, label %873, label %878

873:                                              ; preds = %869
  store float %872, ptr %1, align 4, !tbaa !12
  %874 = getelementptr inbounds nuw i8, ptr %9, i64 4
  %875 = load float, ptr %874, align 4, !tbaa !12
  %876 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %875, ptr %876, align 4, !tbaa !12
  %877 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store float %870, ptr %877, align 4, !tbaa !12
  br label %886

878:                                              ; preds = %869
  %879 = fneg float %872
  store float %879, ptr %1, align 4, !tbaa !12
  %880 = getelementptr inbounds nuw i8, ptr %9, i64 4
  %881 = load float, ptr %880, align 4, !tbaa !12
  %882 = fneg float %881
  %883 = getelementptr inbounds nuw i8, ptr %1, i64 4
  store float %882, ptr %883, align 4, !tbaa !12
  %884 = fneg float %870
  %885 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store float %884, ptr %885, align 4, !tbaa !12
  br label %886

886:                                              ; preds = %873, %878, %609, %818, %688
  %887 = and i32 %313, 7
  call void @llvm.lifetime.end.p0(ptr nonnull %10) #6
  call void @llvm.lifetime.end.p0(ptr nonnull %9) #6
  call void @llvm.lifetime.end.p0(ptr nonnull %8) #6
  call void @llvm.lifetime.end.p0(ptr nonnull %7) #6
  ret i32 %887
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.floor.f32(float) #1

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @__kernel_sinf(float noundef %0, float noundef %1, i32 noundef %2) local_unnamed_addr #0 {
  %4 = tail call float @llvm.fabs.f32(float %0)
  %5 = bitcast float %4 to i32
  %6 = icmp samesign ult i32 %5, 838860800
  %7 = fptosi float %0 to i32
  %8 = icmp eq i32 %7, 0
  %9 = select i1 %6, i1 %8, i1 false
  br i1 %9, label %36, label %10

10:                                               ; preds = %3
  %11 = fmul float %0, %0
  %12 = fmul float %0, %11
  %13 = fmul float %11, f0x2F2EC9D3
  %14 = fadd float %13, f0xB2D72F34
  %15 = fmul float %11, %14
  %16 = fadd float %15, f0x3638EF1B
  %17 = fmul float %11, %16
  %18 = fadd float %17, f0xB9500D01
  %19 = fmul float %11, %18
  %20 = fadd float %19, f0x3C088889
  %21 = icmp eq i32 %2, 0
  br i1 %21, label %22, label %27

22:                                               ; preds = %10
  %23 = fmul float %11, %20
  %24 = fadd float %23, f0xBE2AAAAB
  %25 = fmul float %12, %24
  %26 = fadd float %0, %25
  br label %36

27:                                               ; preds = %10
  %28 = fmul float %1, 5.000000e-01
  %29 = fmul float %12, %20
  %30 = fsub float %28, %29
  %31 = fmul float %11, %30
  %32 = fsub float %31, %1
  %33 = fmul float %12, f0x3E2AAAAB
  %34 = fadd float %32, %33
  %35 = fsub float %0, %34
  br label %36

36:                                               ; preds = %3, %27, %22
  %37 = phi float [ %35, %27 ], [ %26, %22 ], [ %0, %3 ]
  ret float %37
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @__kernel_tanf(float noundef %0, float noundef %1, i32 noundef %2) local_unnamed_addr #0 {
  %4 = bitcast float %0 to i32
  %5 = tail call float @llvm.fabs.f32(float %0)
  %6 = bitcast float %5 to i32
  %7 = icmp samesign ult i32 %6, 830472192
  %8 = fptosi float %0 to i32
  %9 = icmp eq i32 %8, 0
  %10 = select i1 %7, i1 %9, i1 false
  br i1 %10, label %11, label %21

11:                                               ; preds = %3
  %12 = add nsw i32 %2, 1
  %13 = or i32 %12, %6
  %14 = icmp eq i32 %13, 0
  br i1 %14, label %15, label %17

15:                                               ; preds = %11
  %16 = fdiv float 1.000000e+00, %5
  br label %97

17:                                               ; preds = %11
  %18 = icmp eq i32 %2, 1
  %19 = fdiv float -1.000000e+00, %0
  %20 = select i1 %18, float %0, float %19
  br label %97

21:                                               ; preds = %3
  %22 = icmp samesign ugt i32 %6, 1059889471
  br i1 %22, label %23, label %30

23:                                               ; preds = %21
  %24 = icmp slt i32 %4, 0
  %25 = fneg float %1
  %26 = select i1 %24, float %25, float %1
  %27 = fsub float f0x3F490FDA, %5
  %28 = fsub float f0x33222168, %26
  %29 = fadd float %27, %28
  br label %30

30:                                               ; preds = %23, %21
  %31 = phi float [ 0.000000e+00, %23 ], [ %1, %21 ]
  %32 = phi float [ %29, %23 ], [ %0, %21 ]
  %33 = fmul float %32, %32
  %34 = fmul float %33, %33
  %35 = fmul float %34, f0x379BAE5F
  %36 = fsub float f0x38A3F445, %35
  %37 = fmul float %34, %36
  %38 = fadd float %37, f0x3A1A26C8
  %39 = fmul float %34, %38
  %40 = fadd float %39, f0x3B6B6916
  %41 = fmul float %34, %40
  %42 = fadd float %41, f0x3CB327A4
  %43 = fmul float %34, %42
  %44 = fadd float %43, f0x3E088889
  %45 = fmul float %34, f0x37D95384
  %46 = fadd float %45, f0x3895C07A
  %47 = fmul float %34, %46
  %48 = fadd float %47, f0x398137B9
  %49 = fmul float %34, %48
  %50 = fadd float %49, f0x3ABEDE48
  %51 = fmul float %34, %50
  %52 = fadd float %51, 8.863240e-03
  %53 = fmul float %34, %52
  %54 = fadd float %53, f0x3D5D0DD1
  %55 = fmul float %33, %54
  %56 = fmul float %32, %33
  %57 = fadd float %44, %55
  %58 = fmul float %56, %57
  %59 = fadd float %31, %58
  %60 = fmul float %33, %59
  %61 = fadd float %31, %60
  %62 = fmul float %56, f0x3EAAAAAB
  %63 = fadd float %62, %61
  %64 = fadd float %32, %63
  br i1 %22, label %65, label %79

65:                                               ; preds = %30
  %66 = sitofp i32 %2 to float
  %67 = lshr i32 %4, 30
  %68 = and i32 %67, 2
  %69 = sub nsw i32 1, %68
  %70 = sitofp i32 %69 to float
  %71 = fmul float %64, %64
  %72 = fadd float %64, %66
  %73 = fdiv float %71, %72
  %74 = fsub float %73, %63
  %75 = fsub float %32, %74
  %76 = fmul float %75, 2.000000e+00
  %77 = fsub float %66, %76
  %78 = fmul float %77, %70
  br label %97

79:                                               ; preds = %30
  %80 = icmp eq i32 %2, 1
  br i1 %80, label %97, label %81

81:                                               ; preds = %79
  %82 = bitcast float %64 to i32
  %83 = and i32 %82, -4096
  %84 = bitcast i32 %83 to float
  %85 = fsub float %84, %32
  %86 = fsub float %63, %85
  %87 = fdiv float -1.000000e+00, %64
  %88 = bitcast float %87 to i32
  %89 = and i32 %88, -4096
  %90 = bitcast i32 %89 to float
  %91 = fmul float %84, %90
  %92 = fadd float %91, 1.000000e+00
  %93 = fmul float %86, %90
  %94 = fadd float %92, %93
  %95 = fmul float %87, %94
  %96 = fadd float %95, %90
  br label %97

97:                                               ; preds = %79, %81, %65, %17, %15
  %98 = phi float [ %16, %15 ], [ %20, %17 ], [ %78, %65 ], [ %96, %81 ], [ %64, %79 ]
  ret float %98
}

; Function Attrs: nounwind
define dso_local double @asinh(double noundef %0) local_unnamed_addr #2 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp samesign ugt i32 %5, 2146435071
  br i1 %6, label %7, label %9

7:                                                ; preds = %1
  %8 = fadd double %0, %0
  br label %46

9:                                                ; preds = %1
  %10 = icmp samesign ult i32 %5, 1043333120
  %11 = fadd double %0, 1.000000e+300
  %12 = fcmp ogt double %11, 1.000000e+00
  %13 = and i1 %12, %10
  br i1 %13, label %46, label %14

14:                                               ; preds = %9
  %15 = icmp samesign ugt i32 %5, 1102053376
  br i1 %15, label %16, label %20

16:                                               ; preds = %14
  %17 = tail call double @llvm.fabs.f64(double %0)
  %18 = tail call double @__ieee754_log(double noundef %17) #5
  %19 = fadd double %18, f0x3FE62E42FEFA39EF
  br label %41

20:                                               ; preds = %14
  %21 = icmp samesign ugt i32 %5, 1073741824
  br i1 %21, label %22, label %32

22:                                               ; preds = %20
  %23 = tail call double @llvm.fabs.f64(double %0)
  %24 = fmul double %23, 2.000000e+00
  %25 = fmul double %0, %0
  %26 = fadd double %25, 1.000000e+00
  %27 = tail call double @llvm.sqrt.f64(double %26)
  %28 = fadd double %23, %27
  %29 = fdiv double 1.000000e+00, %28
  %30 = fadd double %24, %29
  %31 = tail call double @__ieee754_log(double noundef %30) #5
  br label %41

32:                                               ; preds = %20
  %33 = fmul double %0, %0
  %34 = tail call double @llvm.fabs.f64(double %0)
  %35 = fadd double %33, 1.000000e+00
  %36 = tail call double @llvm.sqrt.f64(double %35)
  %37 = fadd double %36, 1.000000e+00
  %38 = fdiv double %33, %37
  %39 = fadd double %34, %38
  %40 = tail call double @log1p(double noundef %39) #5
  br label %41

41:                                               ; preds = %22, %32, %16
  %42 = phi double [ %19, %16 ], [ %31, %22 ], [ %40, %32 ]
  %43 = icmp sgt i32 %4, 0
  br i1 %43, label %46, label %44

44:                                               ; preds = %41
  %45 = fneg double %42
  br label %46

46:                                               ; preds = %41, %9, %44, %7
  %47 = phi double [ %8, %7 ], [ %45, %44 ], [ %0, %9 ], [ %42, %41 ]
  ret double %47
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @atan(double noundef %0) local_unnamed_addr #0 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp samesign ugt i32 %5, 1141899263
  br i1 %6, label %7, label %19

7:                                                ; preds = %1
  %8 = icmp samesign ugt i32 %5, 2146435072
  br i1 %8, label %14, label %9

9:                                                ; preds = %7
  %10 = icmp eq i32 %5, 2146435072
  %11 = and i64 %2, 4294967295
  %12 = icmp ne i64 %11, 0
  %13 = and i1 %12, %10
  br i1 %13, label %14, label %16

14:                                               ; preds = %9, %7
  %15 = fadd double %0, %0
  br label %91

16:                                               ; preds = %9
  %17 = icmp sgt i32 %4, 0
  %18 = select i1 %17, double f0x3FF921FB54442D18, double f0xBFF921FB54442D18
  br label %91

19:                                               ; preds = %1
  %20 = icmp samesign ult i32 %5, 1071382528
  br i1 %20, label %21, label %26

21:                                               ; preds = %19
  %22 = icmp samesign ult i32 %5, 1042284544
  %23 = fadd double %0, 1.000000e+300
  %24 = fcmp ogt double %23, 1.000000e+00
  %25 = and i1 %24, %22
  br i1 %25, label %91, label %49

26:                                               ; preds = %19
  %27 = tail call double @llvm.fabs.f64(double %0)
  %28 = icmp samesign ult i32 %5, 1072889856
  br i1 %28, label %29, label %40

29:                                               ; preds = %26
  %30 = icmp samesign ult i32 %5, 1072037888
  br i1 %30, label %31, label %36

31:                                               ; preds = %29
  %32 = fmul double %27, 2.000000e+00
  %33 = fadd double %32, -1.000000e+00
  %34 = fadd double %27, 2.000000e+00
  %35 = fdiv double %33, %34
  br label %49

36:                                               ; preds = %29
  %37 = fadd double %27, -1.000000e+00
  %38 = fadd double %27, 1.000000e+00
  %39 = fdiv double %37, %38
  br label %49

40:                                               ; preds = %26
  %41 = icmp samesign ult i32 %5, 1073971200
  br i1 %41, label %42, label %47

42:                                               ; preds = %40
  %43 = fadd double %27, -1.500000e+00
  %44 = fmul double %27, 1.500000e+00
  %45 = fadd double %44, 1.000000e+00
  %46 = fdiv double %43, %45
  br label %49

47:                                               ; preds = %40
  %48 = fdiv double -1.000000e+00, %27
  br label %49

49:                                               ; preds = %21, %36, %31, %47, %42
  %50 = phi i64 [ 3, %47 ], [ 0, %31 ], [ 1, %36 ], [ 2, %42 ], [ 4294967295, %21 ]
  %51 = phi double [ %48, %47 ], [ %35, %31 ], [ %39, %36 ], [ %46, %42 ], [ %0, %21 ]
  %52 = fmul double %51, %51
  %53 = fmul double %52, %52
  %54 = fmul double %53, f0x3F90AD3AE322DA11
  %55 = fadd double %54, f0x3FA97B4B24760DEB
  %56 = fmul double %53, %55
  %57 = fadd double %56, f0x3FB10D66A0D03D51
  %58 = fmul double %53, %57
  %59 = fadd double %58, f0x3FB745CDC54C206E
  %60 = fmul double %53, %59
  %61 = fadd double %60, f0x3FC24924920083FF
  %62 = fmul double %53, %61
  %63 = fadd double %62, f0x3FD555555555550D
  %64 = fmul double %52, %63
  %65 = fmul double %53, f0x3FA2B4442C6A6C2F
  %66 = fsub double f0xBFADDE2D52DEFD9A, %65
  %67 = fmul double %53, %66
  %68 = fadd double %67, f0xBFB3B0F2AF749A6D
  %69 = fmul double %53, %68
  %70 = fadd double %69, f0xBFBC71C6FE231671
  %71 = fmul double %53, %70
  %72 = fadd double %71, f0xBFC999999998EBC4
  %73 = fmul double %53, %72
  br i1 %20, label %74, label %78

74:                                               ; preds = %49
  %75 = fadd double %73, %64
  %76 = fmul double %51, %75
  %77 = fsub double %51, %76
  br label %91

78:                                               ; preds = %49
  %79 = getelementptr inbounds nuw [8 x i8], ptr @atanhi, i64 %50
  %80 = load double, ptr %79, align 8, !tbaa !7
  %81 = fadd double %73, %64
  %82 = fmul double %51, %81
  %83 = getelementptr inbounds nuw [8 x i8], ptr @atanlo, i64 %50
  %84 = load double, ptr %83, align 8, !tbaa !7
  %85 = fsub double %82, %84
  %86 = fsub double %85, %51
  %87 = fsub double %80, %86
  %88 = icmp slt i64 %2, 0
  %89 = fneg double %87
  %90 = select i1 %88, double %89, double %87
  br label %91

91:                                               ; preds = %21, %14, %16, %78, %74
  %92 = phi double [ %90, %78 ], [ %18, %16 ], [ %77, %74 ], [ %15, %14 ], [ %0, %21 ]
  ret double %92
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @cbrt(double noundef %0) local_unnamed_addr #0 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp samesign ugt i32 %5, 2146435071
  br i1 %6, label %7, label %9

7:                                                ; preds = %1
  %8 = fadd double %0, %0
  br label %61

9:                                                ; preds = %1
  %10 = trunc i64 %2 to i32
  %11 = or i32 %5, %10
  %12 = icmp eq i32 %11, 0
  br i1 %12, label %61, label %13

13:                                               ; preds = %9
  %14 = tail call double @llvm.fabs.f64(double %0)
  %15 = icmp samesign ult i32 %5, 1048576
  br i1 %15, label %16, label %27

16:                                               ; preds = %13
  %17 = fmul double %14, f0x4350000000000000
  %18 = bitcast double %17 to i64
  %19 = lshr i64 %18, 32
  %20 = trunc nuw i64 %19 to i32
  %21 = udiv i32 %20, 3
  %22 = add nuw nsw i32 %21, 696219795
  %23 = zext nneg i32 %22 to i64
  %24 = shl nuw nsw i64 %23, 32
  %25 = and i64 %18, 4294967295
  %26 = or disjoint i64 %24, %25
  br label %32

27:                                               ; preds = %13
  %28 = udiv i32 %5, 3
  %29 = add nuw nsw i32 %28, 715094163
  %30 = zext nneg i32 %29 to i64
  %31 = shl nuw nsw i64 %30, 32
  br label %32

32:                                               ; preds = %27, %16
  %33 = phi i64 [ %26, %16 ], [ %31, %27 ]
  %34 = bitcast i64 %33 to double
  %35 = fmul double %34, %34
  %36 = fdiv double %35, %14
  %37 = fmul double %36, %34
  %38 = fadd double %37, f0x3FE15F15F15F15F1
  %39 = fadd double %38, f0x3FF6A0EA0EA0EA0F
  %40 = fdiv double f0x3FE691DE2532C834, %38
  %41 = fsub double %39, %40
  %42 = fdiv double f0x3FF9B6DB6DB6DB6E, %41
  %43 = fadd double %42, f0x3FD6DB6DB6DB6DB7
  %44 = fmul double %43, %34
  %45 = bitcast double %44 to i64
  %46 = and i64 %45, -4294967296
  %47 = add i64 %46, 4294967296
  %48 = bitcast i64 %47 to double
  %49 = fmul double %48, %48
  %50 = fdiv double %14, %49
  %51 = fadd double %48, %48
  %52 = fsub double %50, %48
  %53 = fadd double %51, %50
  %54 = fdiv double %52, %53
  %55 = fmul double %54, %48
  %56 = fadd double %55, %48
  %57 = bitcast double %56 to i64
  %58 = and i64 %2, -9223372036854775808
  %59 = or i64 %58, %57
  %60 = bitcast i64 %59 to double
  br label %61

61:                                               ; preds = %9, %32, %7
  %62 = phi double [ %8, %7 ], [ %60, %32 ], [ %0, %9 ]
  ret double %62
}

; Function Attrs: nounwind
define dso_local double @cos(double noundef %0) local_unnamed_addr #2 {
  %2 = alloca [2 x double], align 16
  call void @llvm.lifetime.start.p0(ptr nonnull %2) #6
  %3 = bitcast double %0 to i64
  %4 = lshr i64 %3, 32
  %5 = trunc nuw i64 %4 to i32
  %6 = and i32 %5, 2147483647
  %7 = icmp samesign ult i32 %6, 1072243196
  br i1 %7, label %8, label %10

8:                                                ; preds = %1
  %9 = tail call double @__kernel_cos(double noundef %0, double noundef 0.000000e+00) #5
  br label %31

10:                                               ; preds = %1
  %11 = icmp samesign ugt i32 %6, 2146435071
  br i1 %11, label %12, label %14

12:                                               ; preds = %10
  %13 = fsub double %0, %0
  br label %31

14:                                               ; preds = %10
  %15 = call i32 @__ieee754_rem_pio2(double noundef %0, ptr noundef nonnull %2) #5
  %16 = and i32 %15, 3
  %17 = load double, ptr %2, align 16, !tbaa !7
  %18 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %19 = load double, ptr %18, align 8, !tbaa !7
  switch i32 %16, label %28 [
    i32 0, label %20
    i32 1, label %22
    i32 2, label %25
    i32 3, label %29
  ]

20:                                               ; preds = %14
  %21 = call double @__kernel_cos(double noundef %17, double noundef %19) #5
  br label %31

22:                                               ; preds = %14
  %23 = call double @__kernel_sin(double noundef %17, double noundef %19, i32 noundef 1) #5
  %24 = fneg double %23
  br label %31

25:                                               ; preds = %14
  %26 = call double @__kernel_cos(double noundef %17, double noundef %19) #5
  %27 = fneg double %26
  br label %31

28:                                               ; preds = %14
  unreachable

29:                                               ; preds = %14
  %30 = call double @__kernel_sin(double noundef %17, double noundef %19, i32 noundef 1) #5
  br label %31

31:                                               ; preds = %29, %25, %22, %20, %12, %8
  %32 = phi double [ %9, %8 ], [ %13, %12 ], [ %21, %20 ], [ %24, %22 ], [ %27, %25 ], [ %30, %29 ]
  call void @llvm.lifetime.end.p0(ptr nonnull %2) #6
  ret double %32
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @expm1(double noundef %0) local_unnamed_addr #0 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, -2147483648
  %6 = icmp eq i32 %5, 0
  %7 = and i32 %4, 2147483647
  %8 = icmp samesign ugt i32 %7, 1078159481
  br i1 %8, label %9, label %28

9:                                                ; preds = %1
  %10 = icmp samesign ugt i32 %7, 1082535489
  br i1 %10, label %11, label %23

11:                                               ; preds = %9
  %12 = icmp samesign ugt i32 %7, 2146435071
  br i1 %12, label %13, label %21

13:                                               ; preds = %11
  %14 = trunc i64 %2 to i32
  %15 = and i32 %4, 1048575
  %16 = or i32 %15, %14
  %17 = icmp eq i32 %16, 0
  %18 = fadd double %0, %0
  %19 = select i1 %6, double %0, double -1.000000e+00
  %20 = select i1 %17, double %19, double %18
  br label %159

21:                                               ; preds = %11
  %22 = fcmp ogt double %0, f0x40862E42FEFA39EF
  br i1 %22, label %159, label %23

23:                                               ; preds = %21, %9
  %24 = icmp ne i32 %5, 0
  %25 = fadd double %0, 1.000000e-300
  %26 = fcmp olt double %25, 0.000000e+00
  %27 = and i1 %26, %24
  br i1 %27, label %159, label %37

28:                                               ; preds = %1
  %29 = icmp samesign ugt i32 %7, 1071001154
  br i1 %29, label %30, label %53

30:                                               ; preds = %28
  %31 = icmp samesign ult i32 %7, 1072734898
  br i1 %31, label %32, label %37

32:                                               ; preds = %30
  br i1 %6, label %33, label %35

33:                                               ; preds = %32
  %34 = fadd double %0, f0xBFE62E42FEE00000
  br label %46

35:                                               ; preds = %32
  %36 = fadd double %0, f0x3FE62E42FEE00000
  br label %46

37:                                               ; preds = %23, %30
  %38 = fmul double %0, f0x3FF71547652B82FE
  %39 = select i1 %6, double 5.000000e-01, double -5.000000e-01
  %40 = fadd double %38, %39
  %41 = fptosi double %40 to i32
  %42 = sitofp i32 %41 to double
  %43 = fmul nnan double %42, f0x3FE62E42FEE00000
  %44 = fsub double %0, %43
  %45 = fmul nnan double %42, f0x3DEA39EF35793C76
  br label %46

46:                                               ; preds = %33, %35, %37
  %47 = phi i32 [ 1, %33 ], [ -1, %35 ], [ %41, %37 ]
  %48 = phi double [ f0x3DEA39EF35793C76, %33 ], [ f0xBDEA39EF35793C76, %35 ], [ %45, %37 ]
  %49 = phi double [ %34, %33 ], [ %36, %35 ], [ %44, %37 ]
  %50 = fsub double %49, %48
  %51 = fsub double %49, %50
  %52 = fsub double %51, %48
  br label %59

53:                                               ; preds = %28
  %54 = icmp samesign ult i32 %7, 1016070144
  br i1 %54, label %55, label %59

55:                                               ; preds = %53
  %56 = fadd double %0, 1.000000e+300
  %57 = fsub double %56, %56
  %58 = fsub double %0, %57
  br label %159

59:                                               ; preds = %53, %46
  %60 = phi i32 [ %47, %46 ], [ 0, %53 ]
  %61 = phi double [ %52, %46 ], [ undef, %53 ]
  %62 = phi double [ %50, %46 ], [ %0, %53 ]
  %63 = fmul double %62, 5.000000e-01
  %64 = fmul double %62, %63
  %65 = fmul double %64, f0x3E8AFDB76E09C32D
  %66 = fsub double f0x3ED0CFCA86E65239, %65
  %67 = fmul double %64, %66
  %68 = fadd double %67, f0xBF14CE199EAADBB7
  %69 = fmul double %64, %68
  %70 = fadd double %69, f0x3F5A01A019FE5585
  %71 = fmul double %64, %70
  %72 = fadd double %71, f0xBFA11111111110F4
  %73 = fmul double %64, %72
  %74 = fadd double %73, 1.000000e+00
  %75 = fmul double %63, %74
  %76 = fsub double 3.000000e+00, %75
  %77 = fsub double %74, %76
  %78 = fmul double %62, %76
  %79 = fsub double 6.000000e+00, %78
  %80 = fdiv double %77, %79
  %81 = fmul double %64, %80
  %82 = icmp eq i32 %60, 0
  br i1 %82, label %83, label %87

83:                                               ; preds = %59
  %84 = fmul double %62, %81
  %85 = fsub double %84, %64
  %86 = fsub double %62, %85
  br label %159

87:                                               ; preds = %59
  %88 = fsub double %81, %61
  %89 = fmul double %62, %88
  %90 = fsub double %89, %61
  %91 = fsub double %90, %64
  switch i32 %60, label %106 [
    i32 -1, label %92
    i32 1, label %96
  ]

92:                                               ; preds = %87
  %93 = fsub double %62, %91
  %94 = fmul double %93, 5.000000e-01
  %95 = fadd double %94, -5.000000e-01
  br label %159

96:                                               ; preds = %87
  %97 = fcmp olt double %62, -2.500000e-01
  br i1 %97, label %98, label %102

98:                                               ; preds = %96
  %99 = fadd nnan double %62, 5.000000e-01
  %100 = fsub double %91, %99
  %101 = fmul double %100, -2.000000e+00
  br label %159

102:                                              ; preds = %96
  %103 = fsub double %62, %91
  %104 = fmul double %103, 2.000000e+00
  %105 = fadd double %104, 1.000000e+00
  br label %159

106:                                              ; preds = %87
  %107 = add i32 %60, -57
  %108 = icmp ult i32 %107, -58
  br i1 %108, label %109, label %123

109:                                              ; preds = %106
  %110 = fsub double %62, %91
  %111 = fadd double %110, 1.000000e+00
  %112 = bitcast double %111 to i64
  %113 = lshr i64 %112, 32
  %114 = trunc nuw i64 %113 to i32
  %115 = shl i32 %60, 20
  %116 = add i32 %115, %114
  %117 = zext i32 %116 to i64
  %118 = shl nuw i64 %117, 32
  %119 = and i64 %112, 4294967295
  %120 = or disjoint i64 %118, %119
  %121 = bitcast i64 %120 to double
  %122 = fadd double %121, -1.000000e+00
  br label %159

123:                                              ; preds = %106
  %124 = icmp samesign ult i32 %60, 20
  br i1 %124, label %125, label %138

125:                                              ; preds = %123
  %126 = lshr i32 2097152, %60
  %127 = sub nuw nsw i32 1072693248, %126
  %128 = zext nneg i32 %127 to i64
  %129 = shl nuw nsw i64 %128, 32
  %130 = bitcast i64 %129 to double
  %131 = fsub double %62, %91
  %132 = fadd double %131, %130
  %133 = bitcast double %132 to i64
  %134 = lshr i64 %133, 32
  %135 = trunc nuw i64 %134 to i32
  %136 = shl nuw nsw i32 %60, 20
  %137 = add i32 %136, %135
  br label %151

138:                                              ; preds = %123
  %139 = shl nuw nsw i32 %60, 20
  %140 = sub nuw nsw i32 1072693248, %139
  %141 = zext nneg i32 %140 to i64
  %142 = shl nuw nsw i64 %141, 32
  %143 = bitcast i64 %142 to double
  %144 = fadd double %91, %143
  %145 = fsub double %62, %144
  %146 = fadd double %145, 1.000000e+00
  %147 = bitcast double %146 to i64
  %148 = lshr i64 %147, 32
  %149 = trunc nuw i64 %148 to i32
  %150 = add i32 %139, %149
  br label %151

151:                                              ; preds = %125, %138
  %152 = phi i32 [ %137, %125 ], [ %150, %138 ]
  %153 = phi i64 [ %133, %125 ], [ %147, %138 ]
  %154 = zext i32 %152 to i64
  %155 = shl nuw i64 %154, 32
  %156 = and i64 %153, 4294967295
  %157 = or disjoint i64 %155, %156
  %158 = bitcast i64 %157 to double
  br label %159

159:                                              ; preds = %21, %23, %151, %109, %102, %98, %92, %83, %55, %13
  %160 = phi double [ %20, %13 ], [ -1.000000e+00, %23 ], [ %58, %55 ], [ %86, %83 ], [ %95, %92 ], [ %101, %98 ], [ %105, %102 ], [ %122, %109 ], [ %158, %151 ], [ +inf, %21 ]
  ret double %160
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @log1p(double noundef %0) local_unnamed_addr #0 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp slt i32 %4, 1071284858
  br i1 %6, label %7, label %25

7:                                                ; preds = %1
  %8 = icmp samesign ugt i32 %5, 1072693247
  br i1 %8, label %9, label %14

9:                                                ; preds = %7
  %10 = fcmp oeq double %0, -1.000000e+00
  br i1 %10, label %144, label %11

11:                                               ; preds = %9
  %12 = fsub double %0, %0
  %13 = fdiv double %12, %12
  br label %144

14:                                               ; preds = %7
  %15 = icmp samesign ult i32 %5, 1042284544
  br i1 %15, label %16, label %29

16:                                               ; preds = %14
  %17 = fadd double %0, f0x4350000000000000
  %18 = fcmp ogt double %17, 0.000000e+00
  %19 = icmp samesign ult i32 %5, 1016070144
  %20 = select i1 %18, i1 %19, i1 false
  br i1 %20, label %144, label %21

21:                                               ; preds = %16
  %22 = fmul double %0, %0
  %23 = fmul double %22, 5.000000e-01
  %24 = fsub double %0, %23
  br label %144

25:                                               ; preds = %1
  %26 = icmp ugt i64 %2, 9218868437227405311
  br i1 %26, label %27, label %35

27:                                               ; preds = %25
  %28 = fadd double %0, %0
  br label %144

29:                                               ; preds = %14
  %30 = add i32 %4, -1
  %31 = icmp ult i32 %30, -1076707645
  br i1 %31, label %32, label %37

32:                                               ; preds = %29
  %33 = fmul double %0, 5.000000e-01
  %34 = fmul double %0, %33
  br label %106

35:                                               ; preds = %25
  %36 = icmp samesign ult i64 %2, 4845873199050653696
  br i1 %36, label %37, label %50

37:                                               ; preds = %29, %35
  %38 = fadd double %0, 1.000000e+00
  %39 = bitcast double %38 to i64
  %40 = lshr i64 %39, 32
  %41 = trunc nuw i64 %40 to i32
  %42 = ashr i32 %41, 20
  %43 = icmp sgt i32 %42, 1023
  %44 = fsub double %0, %38
  %45 = fadd double %44, 1.000000e+00
  %46 = fadd double %38, -1.000000e+00
  %47 = fsub double %0, %46
  %48 = select i1 %43, double %45, double %47
  %49 = fdiv double %48, %38
  br label %52

50:                                               ; preds = %35
  %51 = lshr i32 %4, 20
  br label %52

52:                                               ; preds = %50, %37
  %53 = phi i32 [ %41, %37 ], [ %4, %50 ]
  %54 = phi i32 [ %42, %37 ], [ %51, %50 ]
  %55 = phi double [ %38, %37 ], [ %0, %50 ]
  %56 = phi double [ %49, %37 ], [ 0.000000e+00, %50 ]
  %57 = and i32 %53, 1048575
  %58 = icmp samesign ult i32 %57, 434334
  %59 = bitcast double %55 to i64
  %60 = and i64 %59, 4294967295
  br i1 %58, label %61, label %64

61:                                               ; preds = %52
  %62 = add nsw i32 %54, -1023
  %63 = or disjoint i32 %57, 1072693248
  br label %69

64:                                               ; preds = %52
  %65 = add nsw i32 %54, -1022
  %66 = or disjoint i32 %57, 1071644672
  %67 = sub nuw nsw i32 1048576, %57
  %68 = lshr i32 %67, 2
  br label %69

69:                                               ; preds = %61, %64
  %70 = phi i32 [ %57, %61 ], [ %68, %64 ]
  %71 = phi i32 [ %62, %61 ], [ %65, %64 ]
  %72 = phi i32 [ %63, %61 ], [ %66, %64 ]
  %73 = zext i32 %72 to i64
  %74 = shl nuw nsw i64 %73, 32
  %75 = or disjoint i64 %60, %74
  %76 = bitcast i64 %75 to double
  %77 = fadd double %76, -1.000000e+00
  %78 = icmp eq i32 %70, 0
  %79 = fmul double %77, 5.000000e-01
  %80 = fmul double %77, %79
  br i1 %78, label %81, label %106

81:                                               ; preds = %69
  %82 = fcmp oeq double %77, 0.000000e+00
  br i1 %82, label %83, label %91

83:                                               ; preds = %81
  %84 = icmp eq i32 %71, 0
  br i1 %84, label %144, label %85

85:                                               ; preds = %83
  %86 = sitofp i32 %71 to double
  %87 = fmul nnan double %86, f0x3DEA39EF35793C76
  %88 = fadd double %56, %87
  %89 = fmul nnan double %86, f0x3FE62E42FEE00000
  %90 = fadd double %89, %88
  br label %144

91:                                               ; preds = %81
  %92 = fmul double %77, f0x3FE5555555555555
  %93 = fsub double 1.000000e+00, %92
  %94 = fmul double %80, %93
  %95 = icmp eq i32 %71, 0
  br i1 %95, label %96, label %98

96:                                               ; preds = %91
  %97 = fsub double %77, %94
  br label %144

98:                                               ; preds = %91
  %99 = sitofp i32 %71 to double
  %100 = fmul nnan double %99, f0x3FE62E42FEE00000
  %101 = fmul nnan double %99, f0x3DEA39EF35793C76
  %102 = fadd double %56, %101
  %103 = fsub double %94, %102
  %104 = fsub double %103, %77
  %105 = fsub double %100, %104
  br label %144

106:                                              ; preds = %32, %69
  %107 = phi double [ %34, %32 ], [ %80, %69 ]
  %108 = phi double [ %0, %32 ], [ %77, %69 ]
  %109 = phi double [ undef, %32 ], [ %56, %69 ]
  %110 = phi i32 [ 0, %32 ], [ %71, %69 ]
  %111 = fadd double %108, 2.000000e+00
  %112 = fdiv double %108, %111
  %113 = fmul double %112, %112
  %114 = fmul double %113, f0x3FC2F112DF3E5244
  %115 = fadd double %114, f0x3FC39A09D078C69F
  %116 = fmul double %113, %115
  %117 = fadd double %116, f0x3FC7466496CB03DE
  %118 = fmul double %113, %117
  %119 = fadd double %118, f0x3FCC71C51D8E78AF
  %120 = fmul double %113, %119
  %121 = fadd double %120, f0x3FD2492494229359
  %122 = fmul double %113, %121
  %123 = fadd double %122, f0x3FD999999997FA04
  %124 = fmul double %113, %123
  %125 = fadd double %124, f0x3FE5555555555593
  %126 = fmul double %113, %125
  %127 = icmp eq i32 %110, 0
  br i1 %127, label %128, label %133

128:                                              ; preds = %106
  %129 = fadd double %107, %126
  %130 = fmul double %112, %129
  %131 = fsub double %107, %130
  %132 = fsub double %108, %131
  br label %144

133:                                              ; preds = %106
  %134 = sitofp i32 %110 to double
  %135 = fmul nnan double %134, f0x3FE62E42FEE00000
  %136 = fadd double %107, %126
  %137 = fmul double %112, %136
  %138 = fmul nnan double %134, f0x3DEA39EF35793C76
  %139 = fadd double %109, %138
  %140 = fadd double %139, %137
  %141 = fsub double %107, %140
  %142 = fsub double %141, %108
  %143 = fsub double %135, %142
  br label %144

144:                                              ; preds = %9, %83, %16, %133, %128, %98, %96, %85, %27, %21, %11
  %145 = phi double [ 0.000000e+00, %83 ], [ %13, %11 ], [ %143, %133 ], [ %24, %21 ], [ %28, %27 ], [ %0, %16 ], [ %90, %85 ], [ %97, %96 ], [ %105, %98 ], [ %132, %128 ], [ -inf, %9 ]
  ret double %145
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local double @scalbn(double noundef %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = bitcast double %0 to i64
  %4 = lshr i64 %3, 32
  %5 = trunc nuw i64 %4 to i32
  %6 = lshr i32 %5, 20
  %7 = and i32 %6, 2047
  switch i32 %7, label %26 [
    i32 0, label %8
    i32 2047, label %24
  ]

8:                                                ; preds = %2
  %9 = trunc i64 %3 to i32
  %10 = and i32 %5, 2147483647
  %11 = or i32 %10, %9
  %12 = icmp eq i32 %11, 0
  br i1 %12, label %69, label %13

13:                                               ; preds = %8
  %14 = fmul double %0, f0x4350000000000000
  %15 = bitcast double %14 to i64
  %16 = lshr i64 %15, 32
  %17 = trunc nuw i64 %16 to i32
  %18 = lshr i32 %17, 20
  %19 = and i32 %18, 2047
  %20 = add nsw i32 %19, -54
  %21 = icmp slt i32 %1, -50000
  br i1 %21, label %22, label %26

22:                                               ; preds = %13
  %23 = fmul double %14, 1.000000e-300
  br label %69

24:                                               ; preds = %2
  %25 = fadd double %0, %0
  br label %69

26:                                               ; preds = %2, %13
  %27 = phi double [ %0, %2 ], [ %14, %13 ]
  %28 = phi i32 [ %7, %2 ], [ %20, %13 ]
  %29 = phi i32 [ %5, %2 ], [ %17, %13 ]
  %30 = icmp sgt i32 %1, 50000
  br i1 %30, label %31, label %34

31:                                               ; preds = %26
  %32 = tail call double @llvm.copysign.f64(double 1.000000e+300, double %27)
  %33 = fmul nnan double %32, 1.000000e+300
  br label %69

34:                                               ; preds = %26
  %35 = add nsw i32 %28, %1
  %36 = icmp sgt i32 %35, 2046
  br i1 %36, label %37, label %40

37:                                               ; preds = %34
  %38 = tail call double @llvm.copysign.f64(double 1.000000e+300, double %27)
  %39 = fmul nnan double %38, 1.000000e+300
  br label %69

40:                                               ; preds = %34
  %41 = icmp sgt i32 %35, 0
  br i1 %41, label %42, label %52

42:                                               ; preds = %40
  %43 = and i32 %29, -2146435073
  %44 = shl nuw nsw i32 %35, 20
  %45 = or disjoint i32 %43, %44
  %46 = bitcast double %27 to i64
  %47 = zext i32 %45 to i64
  %48 = shl nuw i64 %47, 32
  %49 = and i64 %46, 4294967295
  %50 = or disjoint i64 %48, %49
  %51 = bitcast i64 %50 to double
  br label %69

52:                                               ; preds = %40
  %53 = icmp slt i32 %35, -53
  br i1 %53, label %54, label %57

54:                                               ; preds = %52
  %55 = tail call double @llvm.copysign.f64(double 1.000000e-300, double %27)
  %56 = fmul nnan double %55, 1.000000e-300
  br label %69

57:                                               ; preds = %52
  %58 = and i32 %29, -2146435073
  %59 = shl nsw i32 %35, 20
  %60 = add nsw i32 %59, 56623104
  %61 = or i32 %60, %58
  %62 = bitcast double %27 to i64
  %63 = zext i32 %61 to i64
  %64 = shl nuw i64 %63, 32
  %65 = and i64 %62, 4294967295
  %66 = or disjoint i64 %64, %65
  %67 = bitcast i64 %66 to double
  %68 = fmul double %67, f0x3C90000000000000
  br label %69

69:                                               ; preds = %8, %57, %54, %42, %37, %31, %24, %22
  %70 = phi double [ %68, %57 ], [ %23, %22 ], [ %25, %24 ], [ %33, %31 ], [ %39, %37 ], [ %51, %42 ], [ %56, %54 ], [ %0, %8 ]
  ret double %70
}

; Function Attrs: nounwind
define dso_local double @sin(double noundef %0) local_unnamed_addr #2 {
  %2 = alloca [2 x double], align 16
  call void @llvm.lifetime.start.p0(ptr nonnull %2) #6
  %3 = bitcast double %0 to i64
  %4 = lshr i64 %3, 32
  %5 = trunc nuw i64 %4 to i32
  %6 = and i32 %5, 2147483647
  %7 = icmp samesign ult i32 %6, 1072243196
  br i1 %7, label %8, label %10

8:                                                ; preds = %1
  %9 = tail call double @__kernel_sin(double noundef %0, double noundef 0.000000e+00, i32 noundef 0) #5
  br label %31

10:                                               ; preds = %1
  %11 = icmp samesign ugt i32 %6, 2146435071
  br i1 %11, label %12, label %14

12:                                               ; preds = %10
  %13 = fsub double %0, %0
  br label %31

14:                                               ; preds = %10
  %15 = call i32 @__ieee754_rem_pio2(double noundef %0, ptr noundef nonnull %2) #5
  %16 = and i32 %15, 3
  %17 = load double, ptr %2, align 16, !tbaa !7
  %18 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %19 = load double, ptr %18, align 8, !tbaa !7
  switch i32 %16, label %27 [
    i32 0, label %20
    i32 1, label %22
    i32 2, label %24
    i32 3, label %28
  ]

20:                                               ; preds = %14
  %21 = call double @__kernel_sin(double noundef %17, double noundef %19, i32 noundef 1) #5
  br label %31

22:                                               ; preds = %14
  %23 = call double @__kernel_cos(double noundef %17, double noundef %19) #5
  br label %31

24:                                               ; preds = %14
  %25 = call double @__kernel_sin(double noundef %17, double noundef %19, i32 noundef 1) #5
  %26 = fneg double %25
  br label %31

27:                                               ; preds = %14
  unreachable

28:                                               ; preds = %14
  %29 = call double @__kernel_cos(double noundef %17, double noundef %19) #5
  %30 = fneg double %29
  br label %31

31:                                               ; preds = %28, %24, %22, %20, %12, %8
  %32 = phi double [ %9, %8 ], [ %13, %12 ], [ %21, %20 ], [ %23, %22 ], [ %26, %24 ], [ %30, %28 ]
  call void @llvm.lifetime.end.p0(ptr nonnull %2) #6
  ret double %32
}

; Function Attrs: nounwind
define dso_local double @tan(double noundef %0) local_unnamed_addr #2 {
  %2 = alloca [2 x double], align 16
  call void @llvm.lifetime.start.p0(ptr nonnull %2) #6
  %3 = bitcast double %0 to i64
  %4 = lshr i64 %3, 32
  %5 = trunc nuw i64 %4 to i32
  %6 = and i32 %5, 2147483647
  %7 = icmp samesign ult i32 %6, 1072243196
  br i1 %7, label %8, label %10

8:                                                ; preds = %1
  %9 = tail call double @__kernel_tan(double noundef %0, double noundef 0.000000e+00, i32 noundef 1) #5
  br label %23

10:                                               ; preds = %1
  %11 = icmp samesign ugt i32 %6, 2146435071
  br i1 %11, label %12, label %14

12:                                               ; preds = %10
  %13 = fsub double %0, %0
  br label %23

14:                                               ; preds = %10
  %15 = call i32 @__ieee754_rem_pio2(double noundef %0, ptr noundef nonnull %2) #5
  %16 = load double, ptr %2, align 16, !tbaa !7
  %17 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %18 = load double, ptr %17, align 8, !tbaa !7
  %19 = shl i32 %15, 1
  %20 = and i32 %19, 2
  %21 = sub nsw i32 1, %20
  %22 = call double @__kernel_tan(double noundef %16, double noundef %18, i32 noundef %21) #5
  br label %23

23:                                               ; preds = %14, %12, %8
  %24 = phi double [ %9, %8 ], [ %13, %12 ], [ %22, %14 ]
  call void @llvm.lifetime.end.p0(ptr nonnull %2) #6
  ret double %24
}

; Function Attrs: nounwind
define dso_local double @tanh(double noundef %0) local_unnamed_addr #2 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = and i32 %4, 2147483647
  %6 = icmp samesign ugt i32 %5, 2146435071
  br i1 %6, label %7, label %16

7:                                                ; preds = %1
  %8 = icmp sgt i64 %2, -1
  %9 = load volatile double, ptr @one, align 8, !tbaa !7
  %10 = fdiv double %9, %0
  %11 = load volatile double, ptr @one, align 8, !tbaa !7
  br i1 %8, label %12, label %14

12:                                               ; preds = %7
  %13 = fadd double %10, %11
  br label %55

14:                                               ; preds = %7
  %15 = fsub double %10, %11
  br label %55

16:                                               ; preds = %1
  %17 = icmp samesign ult i32 %5, 1077280768
  br i1 %17, label %18, label %46

18:                                               ; preds = %16
  %19 = icmp samesign ult i32 %5, 1015021568
  br i1 %19, label %20, label %24

20:                                               ; preds = %18
  %21 = load volatile double, ptr @one, align 8, !tbaa !7
  %22 = fadd double %0, %21
  %23 = fmul double %0, %22
  br label %55

24:                                               ; preds = %18
  %25 = icmp samesign ugt i32 %5, 1072693247
  %26 = load volatile double, ptr @two, align 8, !tbaa !7
  br i1 %25, label %27, label %37

27:                                               ; preds = %24
  %28 = tail call double @llvm.fabs.f64(double %0)
  %29 = fmul double %28, %26
  %30 = tail call double @expm1(double noundef %29) #5
  %31 = load volatile double, ptr @one, align 8, !tbaa !7
  %32 = load volatile double, ptr @two, align 8, !tbaa !7
  %33 = load volatile double, ptr @two, align 8, !tbaa !7
  %34 = fadd double %30, %33
  %35 = fdiv double %32, %34
  %36 = fsub double %31, %35
  br label %50

37:                                               ; preds = %24
  %38 = fneg double %26
  %39 = tail call double @llvm.fabs.f64(double %0)
  %40 = fmul double %39, %38
  %41 = tail call double @expm1(double noundef %40) #5
  %42 = fneg double %41
  %43 = load volatile double, ptr @two, align 8, !tbaa !7
  %44 = fadd double %41, %43
  %45 = fdiv double %42, %44
  br label %50

46:                                               ; preds = %16
  %47 = load volatile double, ptr @one, align 8, !tbaa !7
  %48 = load volatile double, ptr @tiny, align 8, !tbaa !7
  %49 = fsub double %47, %48
  br label %50

50:                                               ; preds = %27, %37, %46
  %51 = phi double [ %36, %27 ], [ %45, %37 ], [ %49, %46 ]
  %52 = fneg double %51
  %53 = icmp slt i64 %2, 0
  %54 = select i1 %53, double %52, double %51
  br label %55

55:                                               ; preds = %50, %20, %14, %12
  %56 = phi double [ %13, %12 ], [ %15, %14 ], [ %23, %20 ], [ %54, %50 ]
  ret double %56
}

; Function Attrs: nounwind
define dso_local float @asinhf(float noundef %0) local_unnamed_addr #2 {
  %2 = bitcast float %0 to i32
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp samesign ult i32 %4, 2139095040
  br i1 %5, label %8, label %6

6:                                                ; preds = %1
  %7 = fadd float %0, %0
  br label %42

8:                                                ; preds = %1
  %9 = icmp samesign ult i32 %4, 830472192
  %10 = fadd float %0, 1.000000e+30
  %11 = fcmp ogt float %10, 1.000000e+00
  %12 = and i1 %11, %9
  br i1 %12, label %42, label %13

13:                                               ; preds = %8
  %14 = icmp samesign ugt i32 %4, 1300234240
  br i1 %14, label %15, label %18

15:                                               ; preds = %13
  %16 = tail call float @__ieee754_logf(float noundef %3) #5
  %17 = fadd float %16, f0x3F317218
  br label %37

18:                                               ; preds = %13
  %19 = icmp samesign ugt i32 %4, 1073741824
  br i1 %19, label %20, label %29

20:                                               ; preds = %18
  %21 = fmul float %3, 2.000000e+00
  %22 = fmul float %0, %0
  %23 = fadd float %22, 1.000000e+00
  %24 = tail call float @llvm.sqrt.f32(float %23)
  %25 = fadd float %3, %24
  %26 = fdiv float 1.000000e+00, %25
  %27 = fadd float %21, %26
  %28 = tail call float @__ieee754_logf(float noundef %27) #5
  br label %37

29:                                               ; preds = %18
  %30 = fmul float %0, %0
  %31 = fadd float %30, 1.000000e+00
  %32 = tail call float @llvm.sqrt.f32(float %31)
  %33 = fadd float %32, 1.000000e+00
  %34 = fdiv float %30, %33
  %35 = fadd float %3, %34
  %36 = tail call float @log1pf(float noundef %35) #5
  br label %37

37:                                               ; preds = %20, %29, %15
  %38 = phi float [ %17, %15 ], [ %28, %20 ], [ %36, %29 ]
  %39 = icmp sgt i32 %2, 0
  br i1 %39, label %42, label %40

40:                                               ; preds = %37
  %41 = fneg float %38
  br label %42

42:                                               ; preds = %37, %8, %40, %6
  %43 = phi float [ %7, %6 ], [ %0, %8 ], [ %41, %40 ], [ %38, %37 ]
  ret float %43
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @atanf(float noundef %0) local_unnamed_addr #0 {
  %2 = bitcast float %0 to i32
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp samesign ugt i32 %4, 1350565887
  br i1 %5, label %6, label %13

6:                                                ; preds = %1
  %7 = icmp samesign ugt i32 %4, 2139095040
  br i1 %7, label %8, label %10

8:                                                ; preds = %6
  %9 = fadd float %0, %0
  br label %84

10:                                               ; preds = %6
  %11 = icmp sgt i32 %2, 0
  %12 = select i1 %11, float f0x3FC90FDB, float f0xBFC90FDB
  br label %84

13:                                               ; preds = %1
  %14 = icmp samesign ult i32 %4, 1054867456
  br i1 %14, label %15, label %20

15:                                               ; preds = %13
  %16 = icmp samesign ult i32 %4, 822083584
  %17 = fadd float %0, 1.000000e+30
  %18 = fcmp ogt float %17, 1.000000e+00
  %19 = and i1 %18, %16
  br i1 %19, label %84, label %42

20:                                               ; preds = %13
  %21 = icmp samesign ult i32 %4, 1066926080
  br i1 %21, label %22, label %33

22:                                               ; preds = %20
  %23 = icmp samesign ult i32 %4, 1060110336
  br i1 %23, label %24, label %29

24:                                               ; preds = %22
  %25 = fmul float %3, 2.000000e+00
  %26 = fadd float %25, -1.000000e+00
  %27 = fadd float %3, 2.000000e+00
  %28 = fdiv float %26, %27
  br label %42

29:                                               ; preds = %22
  %30 = fadd float %3, -1.000000e+00
  %31 = fadd float %3, 1.000000e+00
  %32 = fdiv float %30, %31
  br label %42

33:                                               ; preds = %20
  %34 = icmp samesign ult i32 %4, 1075576832
  br i1 %34, label %35, label %40

35:                                               ; preds = %33
  %36 = fadd float %3, -1.500000e+00
  %37 = fmul float %3, 1.500000e+00
  %38 = fadd float %37, 1.000000e+00
  %39 = fdiv float %36, %38
  br label %42

40:                                               ; preds = %33
  %41 = fdiv float -1.000000e+00, %3
  br label %42

42:                                               ; preds = %15, %29, %24, %40, %35
  %43 = phi float [ %41, %40 ], [ %28, %24 ], [ %32, %29 ], [ %39, %35 ], [ %0, %15 ]
  %44 = phi i64 [ 3, %40 ], [ 0, %24 ], [ 1, %29 ], [ 2, %35 ], [ 4294967295, %15 ]
  %45 = fmul float %43, %43
  %46 = fmul float %45, %45
  %47 = fmul float %46, f0x3C8569D7
  %48 = fadd float %47, f0x3D4BDA59
  %49 = fmul float %46, %48
  %50 = fadd float %49, f0x3D886B35
  %51 = fmul float %46, %50
  %52 = fadd float %51, f0x3DBA2E6E
  %53 = fmul float %46, %52
  %54 = fadd float %53, f0x3E124925
  %55 = fmul float %46, %54
  %56 = fadd float %55, f0x3EAAAAAB
  %57 = fmul float %45, %56
  %58 = fmul float %46, f0x3D15A221
  %59 = fsub float f0xBD6EF16B, %58
  %60 = fmul float %46, %59
  %61 = fadd float %60, f0xBD9D8795
  %62 = fmul float %46, %61
  %63 = fadd float %62, f0xBDE38E38
  %64 = fmul float %46, %63
  %65 = fadd float %64, -2.000000e-01
  %66 = fmul float %46, %65
  br i1 %14, label %67, label %71

67:                                               ; preds = %42
  %68 = fadd float %66, %57
  %69 = fmul float %43, %68
  %70 = fsub float %43, %69
  br label %84

71:                                               ; preds = %42
  %72 = getelementptr inbounds nuw [4 x i8], ptr @atanhi.33, i64 %44
  %73 = load float, ptr %72, align 4, !tbaa !12
  %74 = fadd float %66, %57
  %75 = fmul float %43, %74
  %76 = getelementptr inbounds nuw [4 x i8], ptr @atanlo.34, i64 %44
  %77 = load float, ptr %76, align 4, !tbaa !12
  %78 = fsub float %75, %77
  %79 = fsub float %78, %43
  %80 = fsub float %73, %79
  %81 = icmp slt i32 %2, 0
  %82 = fneg float %80
  %83 = select i1 %81, float %82, float %80
  br label %84

84:                                               ; preds = %15, %10, %71, %67, %8
  %85 = phi float [ %9, %8 ], [ %12, %10 ], [ %83, %71 ], [ %70, %67 ], [ %0, %15 ]
  ret float %85
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @cbrtf(float noundef %0) local_unnamed_addr #0 {
  %2 = bitcast float %0 to i32
  %3 = and i32 %2, -2147483648
  %4 = tail call float @llvm.fabs.f32(float %0)
  %5 = bitcast float %4 to i32
  %6 = icmp samesign ult i32 %5, 2139095040
  br i1 %6, label %9, label %7

7:                                                ; preds = %1
  %8 = fadd float %0, %0
  br label %33

9:                                                ; preds = %1
  %10 = icmp eq i32 %5, 0
  br i1 %10, label %33, label %11

11:                                               ; preds = %9
  %12 = icmp samesign ult i32 %5, 8388608
  %13 = fmul float %4, f0x4B800000
  %14 = bitcast float %13 to i32
  %15 = select i1 %12, i32 %14, i32 %5
  %16 = select i1 %12, i32 642849266, i32 709958130
  %17 = udiv i32 %15, 3
  %18 = add nuw nsw i32 %17, %16
  %19 = bitcast i32 %18 to float
  %20 = fmul float %19, %19
  %21 = fdiv float %20, %4
  %22 = fmul float %21, %19
  %23 = fadd float %22, f0x3F0AF8B0
  %24 = fadd float %23, f0x3FB50750
  %25 = fdiv float f0x3F348EF1, %23
  %26 = fsub float %24, %25
  %27 = fdiv float f0x3FCDB6DB, %26
  %28 = fadd float %27, f0x3EB6DB6E
  %29 = fmul float %28, %19
  %30 = bitcast float %29 to i32
  %31 = or i32 %3, %30
  %32 = bitcast i32 %31 to float
  br label %33

33:                                               ; preds = %9, %11, %7
  %34 = phi float [ %8, %7 ], [ %32, %11 ], [ %0, %9 ]
  ret float %34
}

; Function Attrs: nounwind
define dso_local float @cosf(float noundef %0) local_unnamed_addr #2 {
  %2 = alloca [2 x float], align 4
  call void @llvm.lifetime.start.p0(ptr nonnull %2) #6
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp samesign ult i32 %4, 1061752793
  br i1 %5, label %6, label %8

6:                                                ; preds = %1
  %7 = tail call float @__kernel_cosf(float noundef %0, float noundef 0.000000e+00) #5
  br label %29

8:                                                ; preds = %1
  %9 = icmp samesign ult i32 %4, 2139095040
  br i1 %9, label %12, label %10

10:                                               ; preds = %8
  %11 = fsub float %0, %0
  br label %29

12:                                               ; preds = %8
  %13 = call i32 @__ieee754_rem_pio2f(float noundef %0, ptr noundef nonnull %2) #5
  %14 = and i32 %13, 3
  %15 = load float, ptr %2, align 4, !tbaa !12
  %16 = getelementptr inbounds nuw i8, ptr %2, i64 4
  %17 = load float, ptr %16, align 4, !tbaa !12
  switch i32 %14, label %26 [
    i32 0, label %18
    i32 1, label %20
    i32 2, label %23
    i32 3, label %27
  ]

18:                                               ; preds = %12
  %19 = call float @__kernel_cosf(float noundef %15, float noundef %17) #5
  br label %29

20:                                               ; preds = %12
  %21 = call float @__kernel_sinf(float noundef %15, float noundef %17, i32 noundef 1) #5
  %22 = fneg float %21
  br label %29

23:                                               ; preds = %12
  %24 = call float @__kernel_cosf(float noundef %15, float noundef %17) #5
  %25 = fneg float %24
  br label %29

26:                                               ; preds = %12
  unreachable

27:                                               ; preds = %12
  %28 = call float @__kernel_sinf(float noundef %15, float noundef %17, i32 noundef 1) #5
  br label %29

29:                                               ; preds = %27, %23, %20, %18, %10, %6
  %30 = phi float [ %7, %6 ], [ %19, %18 ], [ %22, %20 ], [ %25, %23 ], [ %28, %27 ], [ %11, %10 ]
  call void @llvm.lifetime.end.p0(ptr nonnull %2) #6
  ret float %30
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @expm1f(float noundef %0) local_unnamed_addr #0 {
  %2 = bitcast float %0 to i32
  %3 = and i32 %2, -2147483648
  %4 = icmp eq i32 %3, 0
  %5 = tail call float @llvm.fabs.f32(float %0)
  %6 = bitcast float %5 to i32
  %7 = icmp samesign ugt i32 %6, 1100331075
  br i1 %7, label %8, label %24

8:                                                ; preds = %1
  %9 = icmp samesign ugt i32 %6, 2139095040
  br i1 %9, label %10, label %12

10:                                               ; preds = %8
  %11 = fadd float %0, %0
  br label %136

12:                                               ; preds = %8
  %13 = icmp eq i32 %6, 2139095040
  br i1 %13, label %14, label %16

14:                                               ; preds = %12
  %15 = select i1 %4, float %0, float -1.000000e+00
  br label %136

16:                                               ; preds = %12
  %17 = icmp samesign ugt i32 %6, 1118925335
  %18 = select i1 %4, i1 %17, i1 false
  br i1 %18, label %136, label %19

19:                                               ; preds = %16
  %20 = icmp ne i32 %3, 0
  %21 = fadd float %0, 1.000000e-30
  %22 = fcmp olt float %21, 0.000000e+00
  %23 = and i1 %22, %20
  br i1 %23, label %136, label %33

24:                                               ; preds = %1
  %25 = icmp samesign ugt i32 %6, 1051816472
  br i1 %25, label %26, label %49

26:                                               ; preds = %24
  %27 = icmp samesign ult i32 %6, 1065686418
  br i1 %27, label %28, label %33

28:                                               ; preds = %26
  br i1 %4, label %29, label %31

29:                                               ; preds = %28
  %30 = fadd float %0, f0xBF317180
  br label %42

31:                                               ; preds = %28
  %32 = fadd float %0, f0x3F317180
  br label %42

33:                                               ; preds = %19, %26
  %34 = fmul float %0, f0x3FB8AA3B
  %35 = select i1 %4, float 5.000000e-01, float -5.000000e-01
  %36 = fadd float %34, %35
  %37 = fptosi float %36 to i32
  %38 = sitofp i32 %37 to float
  %39 = fmul nnan float %38, f0x3F317180
  %40 = fsub float %0, %39
  %41 = fmul nnan float %38, f0x3717F7D1
  br label %42

42:                                               ; preds = %29, %31, %33
  %43 = phi i32 [ 1, %29 ], [ -1, %31 ], [ %37, %33 ]
  %44 = phi float [ f0x3717F7D1, %29 ], [ f0xB717F7D1, %31 ], [ %41, %33 ]
  %45 = phi float [ %30, %29 ], [ %32, %31 ], [ %40, %33 ]
  %46 = fsub float %45, %44
  %47 = fsub float %45, %46
  %48 = fsub float %47, %44
  br label %55

49:                                               ; preds = %24
  %50 = icmp samesign ult i32 %6, 855638016
  br i1 %50, label %51, label %55

51:                                               ; preds = %49
  %52 = fadd float %0, 1.000000e+30
  %53 = fsub float %52, %52
  %54 = fsub float %0, %53
  br label %136

55:                                               ; preds = %49, %42
  %56 = phi i32 [ %43, %42 ], [ 0, %49 ]
  %57 = phi float [ %48, %42 ], [ undef, %49 ]
  %58 = phi float [ %46, %42 ], [ %0, %49 ]
  %59 = fmul float %58, 5.000000e-01
  %60 = fmul float %58, %59
  %61 = fmul float %60, f0x3457EDBB
  %62 = fsub float f0x36867E54, %61
  %63 = fmul float %60, %62
  %64 = fadd float %63, f0xB8A670CD
  %65 = fmul float %60, %64
  %66 = fadd float %65, f0x3AD00D01
  %67 = fmul float %60, %66
  %68 = fadd float %67, f0xBD088889
  %69 = fmul float %60, %68
  %70 = fadd float %69, 1.000000e+00
  %71 = fmul float %59, %70
  %72 = fsub float 3.000000e+00, %71
  %73 = fsub float %70, %72
  %74 = fmul float %58, %72
  %75 = fsub float 6.000000e+00, %74
  %76 = fdiv float %73, %75
  %77 = fmul float %60, %76
  %78 = icmp eq i32 %56, 0
  br i1 %78, label %79, label %83

79:                                               ; preds = %55
  %80 = fmul float %58, %77
  %81 = fsub float %80, %60
  %82 = fsub float %58, %81
  br label %136

83:                                               ; preds = %55
  %84 = fsub float %77, %57
  %85 = fmul float %58, %84
  %86 = fsub float %85, %57
  %87 = fsub float %86, %60
  switch i32 %56, label %102 [
    i32 -1, label %88
    i32 1, label %92
  ]

88:                                               ; preds = %83
  %89 = fsub float %58, %87
  %90 = fmul float %89, 5.000000e-01
  %91 = fadd float %90, -5.000000e-01
  br label %136

92:                                               ; preds = %83
  %93 = fcmp olt float %58, -2.500000e-01
  br i1 %93, label %94, label %98

94:                                               ; preds = %92
  %95 = fadd nnan float %58, 5.000000e-01
  %96 = fsub float %87, %95
  %97 = fmul float %96, -2.000000e+00
  br label %136

98:                                               ; preds = %92
  %99 = fsub float %58, %87
  %100 = fmul float %99, 2.000000e+00
  %101 = fadd float %100, 1.000000e+00
  br label %136

102:                                              ; preds = %83
  %103 = add i32 %56, -57
  %104 = icmp ult i32 %103, -58
  br i1 %104, label %105, label %113

105:                                              ; preds = %102
  %106 = fsub float %58, %87
  %107 = fadd float %106, 1.000000e+00
  %108 = bitcast float %107 to i32
  %109 = shl i32 %56, 23
  %110 = add nsw i32 %109, %108
  %111 = bitcast i32 %110 to float
  %112 = fadd float %111, -1.000000e+00
  br label %136

113:                                              ; preds = %102
  %114 = icmp samesign ult i32 %56, 23
  br i1 %114, label %115, label %124

115:                                              ; preds = %113
  %116 = lshr i32 16777216, %56
  %117 = sub nuw nsw i32 1065353216, %116
  %118 = bitcast i32 %117 to float
  %119 = fsub float %58, %87
  %120 = fadd float %119, %118
  %121 = bitcast float %120 to i32
  %122 = shl nuw nsw i32 %56, 23
  %123 = add nsw i32 %122, %121
  br label %133

124:                                              ; preds = %113
  %125 = shl nuw nsw i32 %56, 23
  %126 = sub nuw nsw i32 1065353216, %125
  %127 = bitcast i32 %126 to float
  %128 = fadd float %87, %127
  %129 = fsub float %58, %128
  %130 = fadd float %129, 1.000000e+00
  %131 = bitcast float %130 to i32
  %132 = add nsw i32 %125, %131
  br label %133

133:                                              ; preds = %115, %124
  %134 = phi i32 [ %123, %115 ], [ %132, %124 ]
  %135 = bitcast i32 %134 to float
  br label %136

136:                                              ; preds = %16, %19, %133, %105, %98, %94, %88, %79, %51, %14, %10
  %137 = phi float [ %11, %10 ], [ %15, %14 ], [ -1.000000e+00, %19 ], [ %54, %51 ], [ %82, %79 ], [ %91, %88 ], [ %97, %94 ], [ %101, %98 ], [ %112, %105 ], [ %135, %133 ], [ +inf, %16 ]
  ret float %137
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @log1pf(float noundef %0) local_unnamed_addr #0 {
  %2 = bitcast float %0 to i32
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp slt i32 %2, 2139095040
  br i1 %5, label %8, label %6

6:                                                ; preds = %1
  %7 = fadd float %0, %0
  br label %135

8:                                                ; preds = %1
  %9 = icmp slt i32 %2, 1054086103
  br i1 %9, label %10, label %34

10:                                               ; preds = %8
  %11 = icmp samesign ugt i32 %4, 1065353215
  br i1 %11, label %12, label %17

12:                                               ; preds = %10
  %13 = fcmp oeq float %0, -1.000000e+00
  br i1 %13, label %135, label %14

14:                                               ; preds = %12
  %15 = fsub float %0, %0
  %16 = fdiv float %15, %15
  br label %135

17:                                               ; preds = %10
  %18 = icmp samesign ult i32 %4, 822083584
  br i1 %18, label %19, label %28

19:                                               ; preds = %17
  %20 = fadd float %0, f0x4C000000
  %21 = fcmp ogt float %20, 0.000000e+00
  %22 = icmp samesign ult i32 %4, 612368384
  %23 = select i1 %21, i1 %22, i1 false
  br i1 %23, label %135, label %24

24:                                               ; preds = %19
  %25 = fmul float %0, %0
  %26 = fmul float %25, 5.000000e-01
  %27 = fsub float %0, %26
  br label %135

28:                                               ; preds = %17
  %29 = add i32 %2, -1
  %30 = icmp ult i32 %29, -1097468385
  br i1 %30, label %31, label %36

31:                                               ; preds = %28
  %32 = fmul float %0, 5.000000e-01
  %33 = fmul float %0, %32
  br label %97

34:                                               ; preds = %8
  %35 = icmp samesign ult i32 %2, 1509949440
  br i1 %35, label %36, label %47

36:                                               ; preds = %28, %34
  %37 = fadd float %0, 1.000000e+00
  %38 = bitcast float %37 to i32
  %39 = ashr i32 %38, 23
  %40 = icmp sgt i32 %39, 127
  %41 = fsub float %0, %37
  %42 = fadd float %41, 1.000000e+00
  %43 = fadd float %37, -1.000000e+00
  %44 = fsub float %0, %43
  %45 = select i1 %40, float %42, float %44
  %46 = fdiv float %45, %37
  br label %49

47:                                               ; preds = %34
  %48 = lshr i32 %2, 23
  br label %49

49:                                               ; preds = %47, %36
  %50 = phi i32 [ %38, %36 ], [ %2, %47 ]
  %51 = phi i32 [ %39, %36 ], [ %48, %47 ]
  %52 = phi float [ %46, %36 ], [ 0.000000e+00, %47 ]
  %53 = and i32 %50, 8388607
  %54 = icmp samesign ult i32 %53, 3474679
  br i1 %54, label %55, label %58

55:                                               ; preds = %49
  %56 = add nsw i32 %51, -127
  %57 = or disjoint i32 %53, 1065353216
  br label %63

58:                                               ; preds = %49
  %59 = add nsw i32 %51, -126
  %60 = or disjoint i32 %53, 1056964608
  %61 = sub nuw nsw i32 8388608, %53
  %62 = lshr i32 %61, 2
  br label %63

63:                                               ; preds = %55, %58
  %64 = phi i32 [ %53, %55 ], [ %62, %58 ]
  %65 = phi i32 [ %56, %55 ], [ %59, %58 ]
  %66 = phi i32 [ %57, %55 ], [ %60, %58 ]
  %67 = bitcast i32 %66 to float
  %68 = fadd float %67, -1.000000e+00
  %69 = icmp eq i32 %64, 0
  %70 = fmul float %68, 5.000000e-01
  %71 = fmul float %68, %70
  br i1 %69, label %72, label %97

72:                                               ; preds = %63
  %73 = fcmp oeq float %68, 0.000000e+00
  br i1 %73, label %74, label %82

74:                                               ; preds = %72
  %75 = icmp eq i32 %65, 0
  br i1 %75, label %135, label %76

76:                                               ; preds = %74
  %77 = sitofp i32 %65 to float
  %78 = fmul nnan float %77, f0x3717F7D1
  %79 = fadd float %52, %78
  %80 = fmul nnan float %77, f0x3F317180
  %81 = fadd float %80, %79
  br label %135

82:                                               ; preds = %72
  %83 = fmul float %68, f0x3F2AAAAB
  %84 = fsub float 1.000000e+00, %83
  %85 = fmul float %71, %84
  %86 = icmp eq i32 %65, 0
  br i1 %86, label %87, label %89

87:                                               ; preds = %82
  %88 = fsub float %68, %85
  br label %135

89:                                               ; preds = %82
  %90 = sitofp i32 %65 to float
  %91 = fmul nnan float %90, f0x3F317180
  %92 = fmul nnan float %90, f0x3717F7D1
  %93 = fadd float %52, %92
  %94 = fsub float %85, %93
  %95 = fsub float %94, %68
  %96 = fsub float %91, %95
  br label %135

97:                                               ; preds = %31, %63
  %98 = phi float [ %33, %31 ], [ %71, %63 ]
  %99 = phi float [ %0, %31 ], [ %68, %63 ]
  %100 = phi float [ undef, %31 ], [ %52, %63 ]
  %101 = phi i32 [ 0, %31 ], [ %65, %63 ]
  %102 = fadd float %99, 2.000000e+00
  %103 = fdiv float %99, %102
  %104 = fmul float %103, %103
  %105 = fmul float %104, f0x3E178897
  %106 = fadd float %105, f0x3E1CD04F
  %107 = fmul float %104, %106
  %108 = fadd float %107, f0x3E3A3325
  %109 = fmul float %104, %108
  %110 = fadd float %109, f0x3E638E29
  %111 = fmul float %104, %110
  %112 = fadd float %111, f0x3E924925
  %113 = fmul float %104, %112
  %114 = fadd float %113, 4.000000e-01
  %115 = fmul float %104, %114
  %116 = fadd float %115, f0x3F2AAAAB
  %117 = fmul float %104, %116
  %118 = icmp eq i32 %101, 0
  br i1 %118, label %119, label %124

119:                                              ; preds = %97
  %120 = fadd float %98, %117
  %121 = fmul float %103, %120
  %122 = fsub float %98, %121
  %123 = fsub float %99, %122
  br label %135

124:                                              ; preds = %97
  %125 = sitofp i32 %101 to float
  %126 = fmul nnan float %125, f0x3F317180
  %127 = fadd float %98, %117
  %128 = fmul float %103, %127
  %129 = fmul nnan float %125, f0x3717F7D1
  %130 = fadd float %100, %129
  %131 = fadd float %130, %128
  %132 = fsub float %98, %131
  %133 = fsub float %132, %99
  %134 = fsub float %126, %133
  br label %135

135:                                              ; preds = %12, %74, %19, %124, %119, %89, %87, %76, %24, %14, %6
  %136 = phi float [ 0.000000e+00, %74 ], [ %16, %14 ], [ %7, %6 ], [ %27, %24 ], [ %0, %19 ], [ %81, %76 ], [ %88, %87 ], [ %96, %89 ], [ %123, %119 ], [ %134, %124 ], [ -inf, %12 ]
  ret float %136
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define dso_local float @scalbnf(float noundef %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = bitcast float %0 to i32
  %4 = tail call float @llvm.fabs.f32(float %0)
  %5 = bitcast float %4 to i32
  %6 = lshr i32 %5, 23
  %7 = icmp eq i32 %5, 0
  br i1 %7, label %56, label %8

8:                                                ; preds = %2
  %9 = icmp samesign ult i32 %5, 2139095040
  br i1 %9, label %12, label %10

10:                                               ; preds = %8
  %11 = fadd float %0, %0
  br label %56

12:                                               ; preds = %8
  %13 = icmp samesign ult i32 %5, 8388608
  br i1 %13, label %14, label %23

14:                                               ; preds = %12
  %15 = fmul float %0, f0x4C000000
  %16 = bitcast float %15 to i32
  %17 = lshr i32 %16, 23
  %18 = and i32 %17, 255
  %19 = add nsw i32 %18, -25
  %20 = icmp slt i32 %1, -50000
  br i1 %20, label %21, label %23

21:                                               ; preds = %14
  %22 = fmul float %15, 1.000000e-30
  br label %56

23:                                               ; preds = %14, %12
  %24 = phi i32 [ %16, %14 ], [ %3, %12 ]
  %25 = phi i32 [ %19, %14 ], [ %6, %12 ]
  %26 = phi float [ %15, %14 ], [ %0, %12 ]
  %27 = icmp sgt i32 %1, 50000
  br i1 %27, label %28, label %31

28:                                               ; preds = %23
  %29 = tail call float @llvm.copysign.f32(float 1.000000e+30, float %26)
  %30 = fmul nnan float %29, 1.000000e+30
  br label %56

31:                                               ; preds = %23
  %32 = add nsw i32 %25, %1
  %33 = icmp sgt i32 %32, 254
  br i1 %33, label %34, label %37

34:                                               ; preds = %31
  %35 = tail call float @llvm.copysign.f32(float 1.000000e+30, float %26)
  %36 = fmul nnan float %35, 1.000000e+30
  br label %56

37:                                               ; preds = %31
  %38 = icmp sgt i32 %32, 0
  br i1 %38, label %39, label %44

39:                                               ; preds = %37
  %40 = and i32 %24, -2139095041
  %41 = shl nuw nsw i32 %32, 23
  %42 = or disjoint i32 %41, %40
  %43 = bitcast i32 %42 to float
  br label %56

44:                                               ; preds = %37
  %45 = icmp slt i32 %32, -23
  br i1 %45, label %46, label %49

46:                                               ; preds = %44
  %47 = tail call float @llvm.copysign.f32(float 1.000000e-30, float %26)
  %48 = fmul nnan float %47, 1.000000e-30
  br label %56

49:                                               ; preds = %44
  %50 = and i32 %24, -2139095041
  %51 = shl nsw i32 %32, 23
  %52 = add nsw i32 %51, 209715200
  %53 = or i32 %52, %50
  %54 = bitcast i32 %53 to float
  %55 = fmul float %54, f0x33000000
  br label %56

56:                                               ; preds = %2, %49, %46, %39, %34, %28, %21, %10
  %57 = phi float [ %11, %10 ], [ %22, %21 ], [ %30, %28 ], [ %36, %34 ], [ %43, %39 ], [ %48, %46 ], [ %55, %49 ], [ %0, %2 ]
  ret float %57
}

; Function Attrs: nounwind
define dso_local float @sinf(float noundef %0) local_unnamed_addr #2 {
  %2 = alloca [2 x float], align 4
  call void @llvm.lifetime.start.p0(ptr nonnull %2) #6
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp samesign ult i32 %4, 1061752793
  br i1 %5, label %6, label %8

6:                                                ; preds = %1
  %7 = tail call float @__kernel_sinf(float noundef %0, float noundef 0.000000e+00, i32 noundef 0) #5
  br label %29

8:                                                ; preds = %1
  %9 = icmp samesign ult i32 %4, 2139095040
  br i1 %9, label %12, label %10

10:                                               ; preds = %8
  %11 = fsub float %0, %0
  br label %29

12:                                               ; preds = %8
  %13 = call i32 @__ieee754_rem_pio2f(float noundef %0, ptr noundef nonnull %2) #5
  %14 = and i32 %13, 3
  %15 = load float, ptr %2, align 4, !tbaa !12
  %16 = getelementptr inbounds nuw i8, ptr %2, i64 4
  %17 = load float, ptr %16, align 4, !tbaa !12
  switch i32 %14, label %25 [
    i32 0, label %18
    i32 1, label %20
    i32 2, label %22
    i32 3, label %26
  ]

18:                                               ; preds = %12
  %19 = call float @__kernel_sinf(float noundef %15, float noundef %17, i32 noundef 1) #5
  br label %29

20:                                               ; preds = %12
  %21 = call float @__kernel_cosf(float noundef %15, float noundef %17) #5
  br label %29

22:                                               ; preds = %12
  %23 = call float @__kernel_sinf(float noundef %15, float noundef %17, i32 noundef 1) #5
  %24 = fneg float %23
  br label %29

25:                                               ; preds = %12
  unreachable

26:                                               ; preds = %12
  %27 = call float @__kernel_cosf(float noundef %15, float noundef %17) #5
  %28 = fneg float %27
  br label %29

29:                                               ; preds = %26, %22, %20, %18, %10, %6
  %30 = phi float [ %7, %6 ], [ %19, %18 ], [ %21, %20 ], [ %24, %22 ], [ %28, %26 ], [ %11, %10 ]
  call void @llvm.lifetime.end.p0(ptr nonnull %2) #6
  ret float %30
}

; Function Attrs: nounwind
define dso_local float @tanf(float noundef %0) local_unnamed_addr #2 {
  %2 = alloca [2 x float], align 4
  call void @llvm.lifetime.start.p0(ptr nonnull %2) #6
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp samesign ult i32 %4, 1061752795
  br i1 %5, label %6, label %8

6:                                                ; preds = %1
  %7 = tail call float @__kernel_tanf(float noundef %0, float noundef 0.000000e+00, i32 noundef 1) #5
  br label %21

8:                                                ; preds = %1
  %9 = icmp samesign ult i32 %4, 2139095040
  br i1 %9, label %12, label %10

10:                                               ; preds = %8
  %11 = fsub float %0, %0
  br label %21

12:                                               ; preds = %8
  %13 = call i32 @__ieee754_rem_pio2f(float noundef %0, ptr noundef nonnull %2) #5
  %14 = load float, ptr %2, align 4, !tbaa !12
  %15 = getelementptr inbounds nuw i8, ptr %2, i64 4
  %16 = load float, ptr %15, align 4, !tbaa !12
  %17 = shl i32 %13, 1
  %18 = and i32 %17, 2
  %19 = sub nsw i32 1, %18
  %20 = call float @__kernel_tanf(float noundef %14, float noundef %16, i32 noundef %19) #5
  br label %21

21:                                               ; preds = %12, %10, %6
  %22 = phi float [ %7, %6 ], [ %20, %12 ], [ %11, %10 ]
  call void @llvm.lifetime.end.p0(ptr nonnull %2) #6
  ret float %22
}

; Function Attrs: nounwind
define dso_local float @tanhf(float noundef %0) local_unnamed_addr #2 {
  %2 = bitcast float %0 to i32
  %3 = tail call float @llvm.fabs.f32(float %0)
  %4 = bitcast float %3 to i32
  %5 = icmp samesign ult i32 %4, 2139095040
  br i1 %5, label %15, label %6

6:                                                ; preds = %1
  %7 = icmp sgt i32 %2, -1
  %8 = load volatile float, ptr @one.41, align 4, !tbaa !12
  %9 = fdiv float %8, %0
  %10 = load volatile float, ptr @one.41, align 4, !tbaa !12
  br i1 %7, label %11, label %13

11:                                               ; preds = %6
  %12 = fadd float %9, %10
  br label %52

13:                                               ; preds = %6
  %14 = fsub float %9, %10
  br label %52

15:                                               ; preds = %1
  %16 = icmp samesign ult i32 %4, 1102053376
  br i1 %16, label %17, label %43

17:                                               ; preds = %15
  %18 = icmp samesign ult i32 %4, 603979776
  br i1 %18, label %19, label %23

19:                                               ; preds = %17
  %20 = load volatile float, ptr @one.41, align 4, !tbaa !12
  %21 = fadd float %0, %20
  %22 = fmul float %0, %21
  br label %52

23:                                               ; preds = %17
  %24 = icmp samesign ugt i32 %4, 1065353215
  %25 = load volatile float, ptr @two.42, align 4, !tbaa !12
  br i1 %24, label %26, label %35

26:                                               ; preds = %23
  %27 = fmul float %3, %25
  %28 = tail call float @expm1f(float noundef %27) #5
  %29 = load volatile float, ptr @one.41, align 4, !tbaa !12
  %30 = load volatile float, ptr @two.42, align 4, !tbaa !12
  %31 = load volatile float, ptr @two.42, align 4, !tbaa !12
  %32 = fadd float %28, %31
  %33 = fdiv float %30, %32
  %34 = fsub float %29, %33
  br label %47

35:                                               ; preds = %23
  %36 = fneg float %25
  %37 = fmul float %3, %36
  %38 = tail call float @expm1f(float noundef %37) #5
  %39 = fneg float %38
  %40 = load volatile float, ptr @two.42, align 4, !tbaa !12
  %41 = fadd float %38, %40
  %42 = fdiv float %39, %41
  br label %47

43:                                               ; preds = %15
  %44 = load volatile float, ptr @one.41, align 4, !tbaa !12
  %45 = load volatile float, ptr @tiny.43, align 4, !tbaa !12
  %46 = fsub float %44, %45
  br label %47

47:                                               ; preds = %26, %35, %43
  %48 = phi float [ %34, %26 ], [ %42, %35 ], [ %46, %43 ]
  %49 = fneg float %48
  %50 = icmp slt i32 %2, 0
  %51 = select i1 %50, float %49, float %48
  br label %52

52:                                               ; preds = %47, %19, %13, %11
  %53 = phi float [ %22, %19 ], [ %51, %47 ], [ %12, %11 ], [ %14, %13 ]
  ret float %53
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_sin(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @sin(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_sinf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @sinf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_cos(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @cos(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_cosf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @cosf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_tan(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @tan(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_tanf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @tanf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_asin(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_asin(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_asinf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_asinf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_acos(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_acos(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_acosf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_acosf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_atan(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @atan(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_atanf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @atanf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_atan2(double noundef %0, double noundef %1) local_unnamed_addr #2 {
  %3 = tail call double @__ieee754_atan2(double noundef %0, double noundef %1) #5
  ret double %3
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_atan2f(float noundef %0, float noundef %1) local_unnamed_addr #2 {
  %3 = tail call float @__ieee754_atan2f(float noundef %0, float noundef %1) #5
  ret float %3
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_sinh(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_sinh(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_sinhf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_sinhf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_cosh(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_cosh(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_coshf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_coshf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_tanh(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @tanh(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_tanhf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @tanhf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_asinh(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @asinh(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_asinhf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @asinhf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_acosh(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_acosh(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_acoshf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_acoshf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_atanh(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_atanh(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_atanhf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_atanhf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_exp(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_exp(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_expf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_expf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_expm1(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @expm1(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_expm1f(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @expm1f(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_log(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_log(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_logf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_logf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_log10(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @__ieee754_log10(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_log10f(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @__ieee754_log10f(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_log1p(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @log1p(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_log1pf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @log1pf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_pow(double noundef %0, double noundef %1) local_unnamed_addr #2 {
  %3 = tail call double @__ieee754_pow(double noundef %0, double noundef %1) #5
  ret double %3
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_powf(float noundef %0, float noundef %1) local_unnamed_addr #2 {
  %3 = tail call float @__ieee754_powf(float noundef %0, float noundef %1) #5
  ret float %3
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_cbrt(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double @cbrt(double noundef %0) #5
  ret double %2
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_cbrtf(float noundef %0) local_unnamed_addr #2 {
  %2 = tail call float @cbrtf(float noundef %0) #5
  ret float %2
}

; Function Attrs: nounwind
define dso_local double @tslang_gpu_log2(double noundef %0) local_unnamed_addr #2 {
  %2 = bitcast double %0 to i64
  %3 = lshr i64 %2, 32
  %4 = trunc nuw i64 %3 to i32
  %5 = add i32 %4, -2146435072
  %6 = icmp ult i32 %5, -2146435071
  br i1 %6, label %7, label %10

7:                                                ; preds = %1
  %8 = tail call double @__ieee754_log(double noundef %0) #5
  %9 = fmul double %8, f0x3FF71547652B82FE
  br label %37

10:                                               ; preds = %1
  %11 = icmp ult i64 %2, 4503599627370496
  %12 = fmul double %0, f0x4350000000000000
  %13 = bitcast double %12 to i64
  %14 = lshr i64 %13, 32
  %15 = trunc nuw i64 %14 to i32
  %16 = select i1 %11, i32 %15, i32 %4
  %17 = select i1 %11, double %12, double %0
  %18 = ashr i32 %16, 20
  %19 = select i1 %11, i32 -1077, i32 -1023
  %20 = add nsw i32 %19, %18
  %21 = and i32 %16, 1048575
  %22 = icmp samesign ugt i32 %21, 434334
  %23 = select i1 %22, i32 1071644672, i32 1072693248
  %24 = zext i1 %22 to i32
  %25 = add nsw i32 %20, %24
  %26 = or disjoint i32 %21, %23
  %27 = bitcast double %17 to i64
  %28 = zext nneg i32 %26 to i64
  %29 = shl nuw nsw i64 %28, 32
  %30 = and i64 %27, 4294967295
  %31 = or disjoint i64 %29, %30
  %32 = bitcast i64 %31 to double
  %33 = sitofp i32 %25 to double
  %34 = tail call double @__ieee754_log(double noundef %32) #5
  %35 = fmul double %34, f0x3FF71547652B82FE
  %36 = fadd double %35, %33
  br label %37

37:                                               ; preds = %10, %7
  %38 = phi double [ %9, %7 ], [ %36, %10 ]
  ret double %38
}

; Function Attrs: nounwind
define dso_local float @tslang_gpu_log2f(float noundef %0) local_unnamed_addr #2 {
  %2 = bitcast float %0 to i32
  %3 = add i32 %2, -2139095040
  %4 = icmp ult i32 %3, -2139095039
  br i1 %4, label %5, label %8

5:                                                ; preds = %1
  %6 = tail call float @__ieee754_logf(float noundef %0) #5
  %7 = fmul float %6, f0x3FB8AA3B
  br label %27

8:                                                ; preds = %1
  %9 = icmp samesign ult i32 %2, 8388608
  %10 = fmul float %0, f0x4C000000
  %11 = bitcast float %10 to i32
  %12 = select i1 %9, i32 %11, i32 %2
  %13 = ashr i32 %12, 23
  %14 = and i32 %12, 8388607
  %15 = icmp samesign ugt i32 %14, 3474675
  %16 = zext i1 %15 to i32
  %17 = select i1 %9, i32 -152, i32 -127
  %18 = add nsw i32 %17, %13
  %19 = add nsw i32 %18, %16
  %20 = select i1 %15, i32 1056964608, i32 1065353216
  %21 = or disjoint i32 %20, %14
  %22 = bitcast i32 %21 to float
  %23 = sitofp i32 %19 to float
  %24 = tail call float @__ieee754_logf(float noundef %22) #5
  %25 = fmul float %24, f0x3FB8AA3B
  %26 = fadd float %25, %23
  br label %27

27:                                               ; preds = %8, %5
  %28 = phi float [ %7, %5 ], [ %26, %8 ]
  ret float %28
}

attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn memory(none) "min-legal-vector-width"="0" "no-builtins" "no-jump-tables"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { nounwind "min-legal-vector-width"="0" "no-builtins" "no-jump-tables"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #4 = { nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write) }
attributes #5 = { nobuiltin nounwind "no-builtins" }
attributes #6 = { nounwind }

!llvm.errno.tbaa = !{!0}
!llvm.module.flags = !{!5, !6}

!0 = !{!1, !2, i64 0}
!1 = !{!"__libc_errno", !2, i64 0}
!2 = !{!"int", !3, i64 0}
!3 = !{!"omnipotent char", !4, i64 0}
!4 = !{!"Simple C/C++ TBAA"}
!5 = !{i32 8, !"PIC Level", i32 2}
!6 = !{i32 7, !"PIE Level", i32 2}
!7 = !{!8, !8, i64 0}
!8 = !{!"double", !3, i64 0}
!9 = !{!2, !2, i64 0}
!10 = distinct !{!10, !11}
!11 = !{!"llvm.loop.mustprogress"}
!12 = !{!13, !13, i64 0}
!13 = !{!"float", !3, i64 0}
!14 = distinct !{!14, !11}
!15 = distinct !{!15, !11}
!16 = distinct !{!16, !11}
!17 = distinct !{!17, !11}
!18 = distinct !{!18, !11}
!19 = distinct !{!19, !11}
!20 = distinct !{!20, !11}
!21 = distinct !{!21, !11}
!22 = distinct !{!22, !23}
!23 = !{!"llvm.loop.unroll.disable"}
!24 = distinct !{!24, !11}
!25 = distinct !{!25, !11}
!26 = distinct !{!26, !23}
!27 = distinct !{!27, !11}
!28 = distinct !{!28, !11}
!29 = distinct !{!29, !11}
!30 = distinct !{!30, !23}
!31 = distinct !{!31, !11}
!32 = distinct !{!32, !23}
!33 = distinct !{!33, !11}
!34 = distinct !{!34, !23}
!35 = distinct !{!35, !11}
!36 = distinct !{!36, !11}
!37 = distinct !{!37, !23}
!38 = distinct !{!38, !11}
!39 = distinct !{!39, !11}
!40 = distinct !{!40, !11}
!41 = distinct !{!41, !11}
!42 = distinct !{!42, !11}
!43 = distinct !{!43, !11}
!44 = distinct !{!44, !11}
!45 = distinct !{!45, !11}
!46 = distinct !{!46, !11}
!47 = distinct !{!47, !11}
!48 = distinct !{!48, !23}
!49 = distinct !{!49, !11}
!50 = distinct !{!50, !11}
!51 = distinct !{!51, !23}
!52 = distinct !{!52, !11}
!53 = distinct !{!53, !11}
!54 = distinct !{!54, !11}
!55 = distinct !{!55, !23}
!56 = distinct !{!56, !11}
!57 = distinct !{!57, !23}
!58 = distinct !{!58, !11}
!59 = distinct !{!59, !23}
!60 = distinct !{!60, !11}
!61 = distinct !{!61, !11}
!62 = distinct !{!62, !23}
!63 = distinct !{!63, !11}
!64 = distinct !{!64, !11}
!65 = distinct !{!65, !11}
