cmake_minimum_required(VERSION 3.16)
project(seewav VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find Cairo using pkg-config
find_package(PkgConfig REQUIRED)
pkg_check_modules(CAIRO REQUIRED cairo)

# Find Threads
find_package(Threads REQUIRED)

# Create executable
add_executable(seewav seewav.cpp)

# Include directories
target_include_directories(seewav PRIVATE ${CAIRO_INCLUDE_DIRS})

# Link libraries
target_link_libraries(seewav PRIVATE
    ${CAIRO_LIBRARIES}
    Threads::Threads
)

# Compiler flags
target_compile_options(seewav PRIVATE
    -Wall -Wextra -O3
    ${CAIRO_CFLAGS_OTHER}
)

# Link directories
target_link_directories(seewav PRIVATE ${CAIRO_LIBRARY_DIRS})

# Install target
install(TARGETS seewav RUNTIME DESTINATION bin)
