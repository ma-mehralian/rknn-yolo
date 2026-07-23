# RKNN API
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(LIB_ARCH aarch64)
else()
    set(LIB_ARCH armhf)
endif()

find_path(RKNN_RT_INCLUDE
    NAMES rknn_api.h
        rknn_custom_op.h
        rknn_matmul_api.h
    PATHS /usr/include "${RKNN_API_DIR}/include"
)

find_library(RKNN_RT_LIB
    NAMES librknnrt.so
    PATHS "usr/lib/" "usr/lib/${LIB_ARCH}-linux-gnu" "${RKNN_API_DIR}/${LIB_ARCH}/"
)

if(RKNN_RT_INCLUDE AND RKNN_RT_LIB)
    message(STATUS "Found Rknn API")
    add_library(RknnAPI SHARED IMPORTED)
    set_target_properties(RknnAPI PROPERTIES
        IMPORTED_IMPLIB ${RKNN_RT_LIB}
        INTERFACE_INCLUDE_DIRECTORIES ${RKNN_RT_INCLUDE}
    )
else()
    message(FATAL_ERROR "RKnn API not found!")
endif()