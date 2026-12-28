cmake_minimum_required(VERSION 3.20)
project(xtempo_hip LANGUAGES C CXX)
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_path(HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS /opt/rocm/include REQUIRED)
find_path(AMD_SMI_INCLUDE_DIR amd_smi/amdsmi.h HINTS /opt/rocm/include REQUIRED)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/xtempo/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init before configuring")
endif()

# Reuse one scheduler, allocator and virtual clock inside the HIP DSO.
set(FAKE_CUDA_XCLOCK ON)
set(BUILD_TESTING OFF)
add_subdirectory(xtempo EXCLUDE_FROM_ALL)
configure_file(src/mi300x.h generated/profile/gh200.h COPYONLY)
target_include_directories(fake_cuda_objects BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated" src)
set_target_properties(fc_xclock PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

add_library(amdhip64 SHARED src/runtime.c src/memory.c src/streams.cpp src/launch.cpp
    xtempo/src/driver_api/compat.c $<TARGET_OBJECTS:fake_cuda_objects>)
target_compile_features(amdhip64 PRIVATE c_std_11 cxx_std_23)
target_include_directories(amdhip64 PUBLIC "${HIP_INCLUDE_DIR}" PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated" src xtempo/include "${CUDA_DRIVER_INCLUDE_DIR}")
target_compile_definitions(amdhip64 PUBLIC __HIP_PLATFORM_AMD__)
target_compile_options(amdhip64 PRIVATE -Wall -Wextra)
target_link_libraries(amdhip64 PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set(hip_map "${CMAKE_CURRENT_SOURCE_DIR}/src/hip.map")
set_target_properties(amdhip64 PROPERTIES SOVERSION 7 LINK_DEPENDS "${hip_map}")
target_link_options(amdhip64 PRIVATE "LINKER:--version-script=${hip_map}" "LINKER:-z,defs")
add_dependencies(amdhip64 fc_xclock)

# AMD SMI's Python wrapper binds all declarations on import.
set(smi_header "${AMD_SMI_INCLUDE_DIR}/amd_smi/amdsmi.h")
add_custom_command(OUTPUT smi_stubs.cpp
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_smi_stubs.py"
        "${smi_header}" "${CMAKE_CURRENT_SOURCE_DIR}/src/smi.cpp"
        "${CMAKE_CURRENT_BINARY_DIR}/smi_stubs.cpp"
    DEPENDS tools/generate_smi_stubs.py "${smi_header}" src/smi.cpp VERBATIM)
add_library(amd_smi SHARED src/smi.cpp smi_stubs.cpp)
target_include_directories(amd_smi SYSTEM PUBLIC "${AMD_SMI_INCLUDE_DIR}")
target_compile_features(amd_smi PRIVATE cxx_std_17)
target_link_libraries(amd_smi PRIVATE Threads::Threads)
set_target_properties(amd_smi PROPERTIES SOVERSION 26 VERSION 26.2.2)

enable_testing()
function(probe name source)
    add_executable(test_${name} tests/${source})
    target_include_directories(test_${name} PRIVATE src)
    target_compile_options(test_${name} PRIVATE -UNDEBUG)
    target_link_libraries(test_${name} PRIVATE amdhip64 ${ARGN} Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 20)
endfunction()
probe(smi smi.cpp amd_smi)
probe(memory memory.c)
probe(streams streams.c)
probe(clock clock.c)
target_include_directories(test_clock PRIVATE xtempo/include)
add_test(NAME clock_skip COMMAND test_clock skip)
set(test_rates "FAKE_CUDA_H2D_BW_GBPS=0.1;FAKE_CUDA_D2H_BW_GBPS=0.2")
set_tests_properties(clock PROPERTIES ENVIRONMENT "${test_rates}")
set_tests_properties(clock_skip PROPERTIES TIMEOUT 20 ENVIRONMENT
    "${test_rates};LD_PRELOAD=$<TARGET_FILE:fc_xclock>;FAKE_CUDA_XCLOCK=1;FAKE_CUDA_SKIP_AHEAD=1")

add_library(test_estimator SHARED tests/estimator.c)
target_include_directories(test_estimator PRIVATE xtempo/include)
target_compile_options(test_estimator PRIVATE -UNDEBUG)
probe(launch launch.cpp test_estimator)
set_tests_properties(launch PROPERTIES ENVIRONMENT "FAKE_CUDA_ESTIMATOR=$<TARGET_FILE:test_estimator>")
add_test(NAME abi COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/abi.py"
    $<TARGET_FILE:amdhip64> $<TARGET_FILE:amd_smi> $<TARGET_FILE:fc_xclock>)
