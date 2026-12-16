cmake_minimum_required(VERSION 3.22)
project(pearl_blackhole_miner CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(tt-metalium REQUIRED)
add_library(pbminer SHARED dev.cpp gddr.cpp ../common/gen.cpp)
set_source_files_properties(../common/gen.cpp PROPERTIES COMPILE_OPTIONS "-march=native")
target_link_libraries(pbminer PRIVATE TT::Metalium)
# gddr.cpp reaches the DRAM tiles and firmware telemetry through tt-metal internals: source-tree and UMD include paths
set(TT_METAL_ROOT $ENV{TT_METAL_HOME} CACHE PATH "tt-metal source tree the library is built against")
set(UMD ${TT_METAL_ROOT}/tt_metal/third_party/umd)
file(GLOB DEP_INC ${TT_METAL_ROOT}/.cpmcache/*/*/include ${TT_METAL_ROOT}/build/_deps/*-src/include)
set_source_files_properties(gddr.cpp PROPERTIES INCLUDE_DIRECTORIES "${TT_METAL_ROOT};${TT_METAL_ROOT}/tt_metal;${TT_METAL_ROOT}/tt_metal/api;\
${TT_METAL_ROOT}/tt_metal/hostdevcommon/api;${TT_METAL_ROOT}/tt_metal/hw/inc;${TT_METAL_ROOT}/tt_metal/include;${UMD}/tt-umd/api;\
${UMD}/tt-umd-workload/api;${UMD}/device/api;${TT_METAL_ROOT}/tt_metal/third_party/tracy/public;${TT_METAL_ROOT}/tt_stl;\
${TT_METAL_ROOT}/build/include;${TT_METAL_ROOT}/build/include/tt-metalium;${DEP_INC}")
find_library(TT_UMD_LIB tt-umd PATHS ${TT_METAL_ROOT}/build/lib NO_DEFAULT_PATH)
target_link_libraries(pbminer PRIVATE ${TT_UMD_LIB})
