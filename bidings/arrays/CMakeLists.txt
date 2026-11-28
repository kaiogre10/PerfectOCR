# ─── Cython: arrays.pyx → arrays.cpp ───
cmake_minimum_required(VERSION 3.25)
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/arrays.cpp"
        # "${CYTHON_DEBUG_OUTPUT_DIR}/arrays.html"
    COMMAND ${Python3_EXECUTABLE} -m cython --cplus -3
            -I "${CMAKE_SOURCE_DIR}"
            -I "${CMAKE_CURRENT_SOURCE_DIR}"
            -I "${CMAKE_SOURCE_DIR}/bidings/container"
            -I "${CMAKE_SOURCE_DIR}/bidings/compiled_utils"
            "${CMAKE_CURRENT_SOURCE_DIR}/arrays.pyx"
            -o "${CMAKE_CURRENT_SOURCE_DIR}/arrays.cpp"
    # COMMAND ${CMAKE_COMMAND} -E rename
    #         "${CMAKE_CURRENT_SOURCE_DIR}/arrays.html"
    #         "${CYTHON_DEBUG_OUTPUT_DIR}/arrays.html"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/arrays.pyx"
            "${CMAKE_SOURCE_DIR}/bidings/container/container.pxd"
            "${CMAKE_SOURCE_DIR}/bidings/container/workers.pxd"
            "${CMAKE_SOURCE_DIR}/bidings/compiled_utils/compiled_utils.pxd"
    COMMENT "Cython: arrays.pyx → arrays.cpp"
    VERBATIM
)

add_library(arrays MODULE
    "${CMAKE_CURRENT_SOURCE_DIR}/arrays.cpp"
    "${CMAKE_SOURCE_DIR}/components/workers/src/poly_gone.cpp"
)

target_include_directories(arrays PRIVATE
    "${CMAKE_SOURCE_DIR}/components/buffer_container/include"
    "${CMAKE_SOURCE_DIR}/components/workers/include"
)

target_link_libraries(arrays PRIVATE
    Python3::Module
    container
)

configure_compiled_target(arrays)
