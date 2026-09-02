cmake_minimum_required(VERSION 3.10)
project(ReactionDiffusion)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(APPLE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++")
    set(CMAKE_OSX_ARCHITECTURES "arm64")
endif()

# add_executable(range_exapnsion src/range_exapnsion.cpp)
add_executable(range_expansion_2sp src/range_expansion_2sp_adaptive.cpp)
add_executable(range_exapnsion_3sp src/range_exapnsion_3sp.cpp)
add_executable(range_expansion_3sp src/range_expansion_3sp_adaptive.cpp)
add_executable(reaction_diffusion src/reaction_diffusion.cpp) 
add_executable(collision src/collision.cpp)