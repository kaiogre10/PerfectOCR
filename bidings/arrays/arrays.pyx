# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False, initializedcheck=False, embedsignature=True
from ..container.container cimport Buffer, get_buffer_ptr, get_array_view, create_new_buffer, check_null_ptr, free_buffer, recover_class, free_buffer_class, get_data_int32, get_rows, get_cols
from libc.stddef cimport size_t
from ..container.workers cimport get_bboxes
from libc.stdint cimport uintptr_t, int32_t
from libcpp cimport bool

cdef enum:
    INVALID_PTR = 0

# cdef inline bool get_3d_view(int dims) noexcept nogil:
#     return dims == 3

def create_new_array(int rows, int cols, int channels, bytes dtype_raw):
    cdef const char* dtype = <char*>dtype_raw
    cdef Buffer* new_array = create_new_buffer(rows, cols, channels, dtype)
    if check_null_ptr(new_array):
        raise RuntimeError("Error creando array")

    return <uintptr_t>new_array

def release_array(uintptr_t ptr_addr):
    free_buffer(ptr_addr)
    return None

def compute_polygons_geometry(uintptr_t arr_ptr, uintptr_t image_ptr, int padding):
    cdef Buffer* bboxes_ptr = get_buffer_ptr(arr_ptr)
    if check_null_ptr(bboxes_ptr):
        free_buffer(image_ptr)
        raise TypeError(f"PUNTERO A BBOXES VACIO")

    cdef Buffer* img = get_buffer_ptr(image_ptr)
    if check_null_ptr(img):
        free_buffer(arr_ptr)
        raise TypeError(f"PUNTERO A FULL IMG VACIO")

    cdef size_t total_buffers = 0
    cdef size_t* total_buffers_ref = &total_buffers

    # calculate_geometry
    cdef Buffer* geometry = get_bboxes(bboxes_ptr, img, padding, total_buffers_ref)
    if check_null_ptr(geometry):
        free_buffer(arr_ptr)
        free_buffer(image_ptr)
        raise TypeError(f"PUNTERO PACK GEOMETRIA NULO")

    if total_buffers < 3:
        free_buffer_class(geometry)
        free_buffer(arr_ptr)
        free_buffer(image_ptr)
        raise TypeError(f"CONTEO POR REFERENCIA ERRONEO")

    cdef size_t buffer_cropp = total_buffers-3
    cdef size_t bboxes_idx = total_buffers-2
    cdef size_t centroids_idx = total_buffers-1

    cdef Buffer* centroids = recover_class(centroids_idx, geometry)
    if check_null_ptr(centroids):
        free_buffer(image_ptr)
        free_buffer_class(geometry)
        raise TypeError("PUNTEROS NULOS DE CENTROIDES")

    cdef Buffer* bboxs = recover_class(bboxes_idx, geometry)
    if check_null_ptr(bboxs):
        free_buffer(image_ptr)
        free_buffer_class(geometry)
        raise TypeError("PUNTEROS NULOS DE BBOXES")

    cdef Buffer* all_images = recover_class(buffer_cropp, geometry)

    return <uintptr_t>centroids, <uintptr_t>bboxs, <uintptr_t>all_images, <uintptr_t>geometry

def get_array(uintptr_t arr_ptr, bytes dtype_raw, int dims):
    cdef const char* dtype = <char*>dtype_raw
    return get_array_view(arr_ptr, dtype, dims)

cdef inline bool _validate_bounds(size_t rows, size_t start, size_t end):
    return (start < rows) and ((start + end) < rows)

# 1. Vista de 1 Dimensión (float = 4 bytes)
def get_array_view_1d_int32(uintptr_t ptr_addr):
    cdef Buffer* buffer = get_buffer_ptr(ptr_addr)
    cdef size_t total_rows = <size_t>get_rows(buffer)
    cdef const int32_t* ptr = get_data_int32(buffer)
    return <int32_t[:total_rows]> ptr

# # 2. Vista de 2 Dimensiones (int32_t = 4 bytes)

def get_array_view_2d_int32(uintptr_t ptr_addr, int begging=0, int offset=0):
    cdef Buffer* buffer = get_buffer_ptr(ptr_addr)
    
    cdef size_t total_rows = <size_t>get_rows(buffer)
    cdef size_t start = <size_t>begging
    cdef size_t end = <size_t>offset

    if not _validate_bounds(total_rows, start, end):
        raise IndexError(f"INDICE SOLICITADO FUERA DE LIMITES: TOTAL ROWS: {total_rows}, SOL: {begging}")

    cdef size_t cols = <size_t>get_cols(buffer)
    cdef const int32_t* ptr = get_data_int32(buffer)

    # Si no se pide slicing (valores por defecto), expone todo el bloque
    if start == 0 and end == 0:
        return <int32_t[:total_rows, :cols]> ptr

    # Si count es 0 pero hay start, toma desde start hasta el final
    cdef size_t n_rows = (total_rows - start) if end == 0 else end

    # Desplaza el puntero en C y crea la vista solo sobre las filas pedidas
    return <int32_t[:n_rows, :cols]> (ptr + start * cols)

# # 3. Vista de 3 Dimensiones (uint8_t = 1 byte)
# def get_array_view_3d(uintptr_t ptr_addr, size_t dim0, size_t dim1, size_t dim2):
#     cdef uint8_t* ptr = <uint8_t*> ptr_addr
#     cdef uint8_t[:, :, :] vista = <uint8_t[:dim0, :dim1, :dim2]> ptr
#     return vista
