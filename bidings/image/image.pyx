# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False, initializedcheck=False, embedsignature=True
from libc.stddef cimport size_t
from libc.string cimport memcpy
from libc.stdint cimport uintptr_t, uint8_t
from ..container.container cimport Buffer, get_buffer_ptr, create_new_buffer, check_null_ptr, get_rows, get_cols, get_size, get_data, free_buffer, get_all_buffer_addrs_size, free_crops, get_empty_struct, get_data_uint8
from ..container.workers cimport load_image, rotate_image, check_loader
from libcpp cimport bool

cdef inline uintptr_t NULL_PYTHON_PTR = <uintptr_t>0

def elemental_params(bool val):
    return check_loader(val)

def load(bytes filepath_raw):
    cdef const char* filepath = <char*>filepath_raw
    cdef Buffer* buffer = load_image(filepath)
    if check_null_ptr(buffer):
        return NULL_PYTHON_PTR

    return <uintptr_t>buffer

def get_image_array(uintptr_t ptr_addr):
    cdef Buffer* buffer = get_buffer_ptr(ptr_addr)
    cdef size_t cols = <size_t>get_cols(buffer)
    cdef size_t total_rows = <size_t>get_rows(buffer)
    cdef uint8_t* ptr = get_data_uint8(buffer)
    return <uint8_t[:total_rows, :cols]> ptr

def release_img(uintptr_t ptr_addr):
    free_buffer(ptr_addr)
    return None

def release_crops(uintptr_t cropped_buffer_ptr, uintptr_t addr_aos, size_t total_crops):
    free_crops(cropped_buffer_ptr, addr_aos, total_crops)
    return None

def rotate(uintptr_t ptr_addr, double angle, double center_x, double center_y):
    cdef Buffer* source = get_buffer_ptr(ptr_addr)
    if check_null_ptr(source):
        return NULL_PYTHON_PTR

    cdef Buffer* rotated = get_empty_struct()

    rotated = rotate_image(source, angle, center_x, center_y)
    if check_null_ptr(rotated):
        return NULL_PYTHON_PTR

    return <uintptr_t>rotated

cdef inline Buffer* _copy_image(uintptr_t ptr_addr, const char* dtype) noexcept:
    cdef Buffer* buffer = get_buffer_ptr(ptr_addr)
    if check_null_ptr(buffer):
        return NULL

    cdef int cols = get_cols(buffer)
    cdef int rows = get_rows(buffer)
    cdef int channels = 1

    cdef Buffer* new_buffer = create_new_buffer(rows, cols, channels, dtype)

    if check_null_ptr(new_buffer):
        return NULL

    cdef uint8_t* old_data = get_data_uint8(buffer)
    cdef uint8_t* new_data = get_data_uint8(new_buffer)
    cdef size_t total_bytes = get_size(buffer)

    memcpy(new_data, old_data, total_bytes)
    return new_buffer

def copy_image(uintptr_t ptr_addr, bytes dtype_raw):
    cdef const char* dtype = <char*>dtype_raw
    cdef Buffer* copy = _copy_image(ptr_addr, dtype)
    if check_null_ptr(copy):
        raise RuntimeError("Error copiando imagen")

    return <uintptr_t>copy
    
def get_crops_ptr(uintptr_t grouped_crops, size_t total_buffers):
    """No acepta individuales"""
    cdef Buffer* grouped_buffers = get_buffer_ptr(grouped_crops)  # Crops
    cdef size_t* buffer_list_size = get_all_buffer_addrs_size(grouped_buffers, total_buffers)   # Indice de punteros
    buffer_list = [buffer_list_size[i] for i in range(total_buffers)]   # LIsta de punteros para python

    if len(buffer_list) != total_buffers:
        return NULL_PYTHON_PTR

    cdef Buffer* last_array = get_buffer_ptr(buffer_list[total_buffers - 1])
    if check_null_ptr(last_array):
        return NULL_PYTHON_PTR

    return buffer_list
