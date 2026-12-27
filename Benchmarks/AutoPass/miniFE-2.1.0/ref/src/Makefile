#-----------------------------------------------------------------------

MINIFE_TYPES =  \
        -DMINIFE_SCALAR=double   \
        -DMINIFE_LOCAL_ORDINAL=int      \
        -DMINIFE_GLOBAL_ORDINAL=int

MINIFE_MATRIX_TYPE = -DMINIFE_CSR_MATRIX
# MINIFE_MATRIX_TYPE = -DMINIFE_ELL_MATRIX

#-----------------------------------------------------------------------

# TODO CHECK UPDATE: 重构编译器和 MPI 开关配置，支持命令行自定义。
#
# ── 可自定义变量 ──────────────────────────────────────────────
#
# USE_MPI  : 是否启用 MPI。0=串行（默认），1=MPI 并行
#            示例: make USE_MPI=1
#
# CXX_BASE : 串行模式下的 C++ 编译器（默认 g++，可改为 clang++）
#            MPI 模式下固定为 mpicxx，底层编译器通过
#            OMPI_CXX 或 MPICH_CXX 环境变量指定
#            示例: make CXX_BASE=clang++
#            示例: OMPI_CXX=clang++ make USE_MPI=1
#
# CC_BASE  : 串行模式下的 C 编译器（默认 gcc，可改为 clang）
#            示例: make CC_BASE=clang
#
# CFLAGS   : C/C++ 编译优化选项（默认 -O3 -g）
#            示例: make CFLAGS="-O2 -march=native"
# ─────────────────────────────────────────────────────────────

USE_MPI  ?= 0
CXX_BASE ?= g++
CC_BASE  ?= gcc

ifeq ($(USE_MPI),1)
  CXX      = mpicxx
  CC       = mpicc
  MPI_DEFS = -DHAVE_MPI -DMPICH_IGNORE_CXX_SEEK
else
  CXX      = $(CXX_BASE)
  CC       = $(CC_BASE)
  MPI_DEFS =
endif

CFLAGS   ?= -O3 -g
CXXFLAGS  = $(CFLAGS)

CPPFLAGS = -I. -I../utils -I../fem $(MINIFE_TYPES) $(MINIFE_MATRIX_TYPE) \
	$(MPI_DEFS) \
	-DMINIFE_REPORT_RUSAGE

LDFLAGS=
LIBS=

include make_targets

