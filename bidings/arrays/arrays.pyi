import numpy as np
from typing import Any, Tuple

def create_new_array(rows: int, cols: int, depth: int, raw_dtype: bytes) -> int: ...
def get_array(arr_ptr: int, dtype_raw: bytes, dims: int) -> np.ndarray[Any, Any]: ...
def release_array(ptr_addr: int) -> None: ...
def reset_vals(ptr_addr: int) -> None: ...
def compute_polygons_geometry(arr_ptr: int, img_ptr: int, padding: int) -> Tuple[int, ...]: ...
def get_array_view_2d_int32(ptr_addr: int, beggining: int, offset: int) -> np.ndarray[Any, np.dtype[np.int32]]:
    """
    Si beggining y offset son 0 devuelve la vista del array completo
    Para solicitar un array un eje en especifico se indica con Begginig y se especifica offset == 1 (una unica fila)
    Y para haces un slicing view basico: buffer[[begginig, offset], :] se debe de indicar el inicio y cuantos indices abarcar (offset)
    """

def get_array_view_1d_int32(ptr_addr: int) -> np.ndarray[Any, np.dtype[np.int32]]:
    """Devuelve un array plano"""