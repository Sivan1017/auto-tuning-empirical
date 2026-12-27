#default build suggestion of MPI + OPENMP with gcc on Livermore machines you might have to change the compiler name

SHELL = /bin/sh
.SUFFIXES: .cc .o

LULESH_EXEC = lulesh2.0

MPI_INC = /opt/local/include/openmpi
MPI_LIB = /opt/local/lib

# TODO CHECK UPDATE: 重构编译器和功能开关配置，支持命令行自定义。
#
# ── 可自定义变量 ──────────────────────────────────────────────
#
# USE_MPI    : 是否启用 MPI。0=串行，1=MPI 并行（默认 0）
#              示例: make USE_MPI=1
#
# USE_OPENMP : 是否启用 OpenMP。0=关闭，1=开启（默认 1）
#              示例: make USE_OPENMP=0
#
# CXX_BASE   : 串行模式下使用的编译器（默认 g++，可改为 clang++）
#              MPI 模式下编译器固定为 mpicxx（底层编译器通过
#              OMPI_CXX 或 MPICH_CXX 环境变量指定）
#              示例: make CXX_BASE=clang++
#              示例: OMPI_CXX=clang++ make USE_MPI=1
#
# CXXFLAGS   : 编译选项（不含 -fopenmp 和 -DUSE_MPI，这两项由
#              USE_OPENMP / USE_MPI 自动注入）
#              默认: -g -O3 -I. -Wall
#              示例: make CXXFLAGS="-O2 -march=native -I."
#
# LDFLAGS    : 链接选项（不含 -fopenmp，由 USE_OPENMP 自动注入）
#              默认: -g -O3
# ─────────────────────────────────────────────────────────────

USE_MPI    ?= 0
USE_OPENMP ?= 1
CXX_BASE   ?= g++

# 根据 USE_MPI 选择编译器，并生成 -DUSE_MPI 预处理宏
ifeq ($(USE_MPI),1)
  CXX      = mpicxx
  MPI_DEF  = -DUSE_MPI=1
else
  CXX      = $(CXX_BASE)
  MPI_DEF  = -DUSE_MPI=0
endif

# 根据 USE_OPENMP 生成 -fopenmp 标志
ifeq ($(USE_OPENMP),1)
  OMP_FLAGS = -fopenmp
else
  OMP_FLAGS =
endif

# 用户可在命令行覆盖 CXXFLAGS / LDFLAGS（不含 omp 和 MPI 宏，下面自动追加）
CXXFLAGS ?= -g -O3 -I. -Wall
LDFLAGS  ?= -g -O3

SOURCES2.0 = \
	lulesh.cc \
	lulesh-comm.cc \
	lulesh-viz.cc \
	lulesh-util.cc \
	lulesh-init.cc
OBJECTS2.0 = $(SOURCES2.0:.cc=.o)

#common places you might find silo on the Livermore machines.
#SILO_INCDIR = /opt/local/include
#SILO_LIBDIR = /opt/local/lib

#If you do not have silo and visit you can get them at:
#silo:  https://wci.llnl.gov/codes/silo/downloads.html
#visit: https://wci.llnl.gov/codes/visit/download.html

#below is an example of how to make with silo, hdf5 to get visualization; by default all this is turned off.
#CXXFLAGS = -g -DVIZ_MESH -I${SILO_INCDIR} -Wall -Wno-pragmas
#LDFLAGS = -g -L${SILO_LIBDIR} -Wl,-rpath -Wl,${SILO_LIBDIR} -lsiloh5 -lhdf5

# TODO CHECK UPDATE: 编译和链接规则改为引用拆分后的变量，
# OMP_FLAGS 和 MPI_DEF 自动追加，用户的 CXXFLAGS 覆盖不影响这两项。
.cc.o: lulesh.h
	@echo "Building $<"
	$(CXX) -c $(CXXFLAGS) $(OMP_FLAGS) $(MPI_DEF) -o $@  $<

all: $(LULESH_EXEC)

$(LULESH_EXEC): $(OBJECTS2.0)
	@echo "Linking"
	$(CXX) $(OBJECTS2.0) $(LDFLAGS) $(OMP_FLAGS) -lm -o $@

clean:
	/bin/rm -f *.o *~ $(OBJECTS) $(LULESH_EXEC)
	/bin/rm -rf *.dSYM

tar: clean
	cd .. ; tar cvf lulesh-2.0.tar LULESH-2.0 ; mv lulesh-2.0.tar LULESH-2.0

