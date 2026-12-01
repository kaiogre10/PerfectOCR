# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False, initializedcheck=False, embedsignature=True
from libc.string cimport strcmp, strlen
from libc.stddef cimport size_t
from libcpp cimport bool
cimport numpy as cnp

cnp.import_array()

cdef int _max_size = 20000000

cdef inline int _get_dtype(const char* dtype) noexcept nogil:
    """
    Convierte una cadena de tipo de dato de C en el enumerador NPY_TYPES de NumPy.

    Parameters
    ----------
    dtype : const char*
        Nombre del tipo de dato como cadena de bytes terminada en nulo.
        Valores soportados:
        ``b"uint8"``, ``b"uint16"``, ``b"uint32"``, ``b"uint64"``,
        ``b"int8"``, ``b"int16"``, ``b"int32"``, ``b"int64"``,
        ``b"float32"``, ``b"float64"``.

    Returns
    -------
    int
        Constante entera correspondiente de ``NPY_TYPES``, o ``-1`` si el tipo
        no es reconocido:

        - ``b"int8"``    -> ``NPY_INT8`` (1)
        - ``b"uint8"``   -> ``NPY_UINT8`` (2)
        - ``b"int16"``   -> ``NPY_INT16`` (3)
        - ``b"uint16"``  -> ``NPY_UINT16`` (4)
        - ``b"int32"``   -> ``NPY_INT32`` (5)
        - ``b"uint32"``  -> ``NPY_UINT32`` (6)
        - ``b"int64"``   -> ``NPY_INT64`` (7 en Linux/macOS 64-bit, 9 en Windows)
        - ``b"uint64"``  -> ``NPY_UINT64`` (8 en Linux/macOS 64-bit, 10 en Windows)
        - ``b"float32"`` -> ``NPY_FLOAT32`` (11)
        - ``b"float64"`` -> ``NPY_FLOAT64`` (12)
        - Desconocido    -> ``-1``
    """
    if strcmp(dtype, b"uint8") == 0: return cnp.NPY_UINT8
    elif strcmp(dtype, b"uint16") == 0: return cnp.NPY_UINT16
    elif strcmp(dtype, b"uint32") == 0: return cnp.NPY_UINT32
    elif strcmp(dtype, b"uint64") == 0: return cnp.NPY_UINT64
    elif strcmp(dtype, b"int8") == 0: return cnp.NPY_INT8
    elif strcmp(dtype, b"int16") == 0: return cnp.NPY_INT16
    elif strcmp(dtype, b"int32") == 0: return cnp.NPY_INT32
    elif strcmp(dtype, b"int64") == 0: return cnp.NPY_INT64
    elif strcmp(dtype, b"float32") == 0: return cnp.NPY_FLOAT32
    elif strcmp(dtype, b"float64") == 0: return cnp.NPY_FLOAT64
    return -1

cdef inline size_t _get_dtype_size(char last) noexcept nogil:
    if last == b"8": # Termina en 8 (uint8, int8), ascci = 56
        return 1
    elif last == b"6": # Termina en 16 (uint16, int16), ascii=54
        return 2
    elif last == b"2": # Termina en 32, ascii=50
        return 4
    elif last == b"4": # Termina en 64, ascii=52
        return 8
    elif last == b"e":
        return sizeof(size_t)
    return 0

cdef size_t get_arr_dtype_size(const char* dtype) noexcept nogil:
    cdef size_t len_type = strlen(dtype)

    # Validación mínima de seguridad para dtypes estándar (ej: "int8", "float32")
    if 3 >= len_type:
        return 0
    # Evaluamos el último carácter
    cdef char last = dtype[len_type - 1]
    return _get_dtype_size(last)

cdef object array_view(void* data_view, int rows_view, int cols_view, int channels_view, const char* dtype, int dims_req) noexcept:
    cdef cnp.intp_t shape_dims[3]
    cdef int nd = dims_req

    cdef int type_num = _get_dtype(dtype)
    if type_num < 0:
        return None

    # Asignar la geometría del arreglo usando el flag'tridimentional_view'
    shape_dims[0] = rows_view
    if dims_req == 3:
        shape_dims[1] = cols_view
        shape_dims[2] = channels_view
    else:
        shape_dims[1] = cols_view

    # 3. Retornamos la vista del ndarray generada directamente desde la API de C
    return cnp.PyArray_SimpleNewFromData(nd, shape_dims, type_num, data_view)

cdef bool validate_arr_vals(int rows, int cols, int channels) noexcept:
    return (rows > 0 and cols > 0 and channels > 0) and (rows * cols * channels < _max_size)
