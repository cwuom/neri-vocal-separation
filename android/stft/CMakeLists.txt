cmake_minimum_required(VERSION 3.22)
project(nvs_stft LANGUAGES CXX)

# Short-time Fourier transform and inverse for the phone, no Android dependency; builds and tests on a computer too:
#   cmake -S android/stft -B build/stft && cmake --build build/stft && ctest --test-dir build/stft
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(nvs_stft STATIC vocalsep/neri_vocalsep_fft.cpp vocalsep/neri_vocalsep_stft.cpp)
target_include_directories(nvs_stft PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(nvs_stft PRIVATE -O3 -Wall -Wextra)

include(CTest)
if(BUILD_TESTING)
    add_executable(nvs_stft_test tests/neri_vocalsep_test.cpp)
    target_compile_options(nvs_stft_test PRIVATE -UNDEBUG)
    target_link_libraries(nvs_stft_test PRIVATE nvs_stft)
    add_test(NAME nvs_stft_test COMMAND nvs_stft_test)
endif()
