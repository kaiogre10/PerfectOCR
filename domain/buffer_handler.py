from typing import Tuple, Optional, Any
import sys
import numpy as np
from numpy import typing
from bidings import image
from bidings import arrays

_FORMATTER_FILE = "/home/kaiogre05/PerfectOCR/domain/data_formatter.py"
_FORMATTER_CLASS = "DataFormatter"

class ImageBuffer:
    """Contenedor de direcciones en memoria para imágenes en búfer de C."""
    __slots__ = ('_img_ptr', '_data', '_shape', "_dtype")
    def __new__(cls, img_ptr: int):
        c = sys._getframe(1).f_code # type: ignore
        initializer = c.co_qualname
        if c.co_filename != _FORMATTER_FILE or not initializer.startswith(_FORMATTER_CLASS):
            raise PermissionError("\n"f"[{__class__.__name__.upper()}] SOLO SE PERMITE ACCESO DEL FORMATTER: [{initializer.split('.')[0].upper()}] NO PERMITIDO")
        return super().__new__(cls)
    
    def __init__(self, img_ptr: int):
        self._img_ptr: int = img_ptr
        self._data: Optional[np.ndarray[Any, np.dtype[np.uint8]]] = None
        self._shape: Optional[Tuple[int, int]] = None

    @property
    def data(self) -> np.ndarray[Any, np.dtype[np.uint8]]:
        if self._data is None:
            if not self._img_ptr:
                raise AttributeError("Se requiere 'img_ptr' o 'data' para obtener el arreglo.")

            if not isinstance(self._img_ptr, int):  # type: ignore
                raise ValueError("TYṔO DE PUNTERO INVÁLIDO")

            self._data = np.asarray(image.get_image_array(self._img_ptr), dtype=np.uint8, order="C")
            if self._data.size < 1:
                return np.empty(1, dtype=np.uint8)

        return self._data

    @property
    def shape(self) -> Tuple[int, int]:
        if self._shape is None:
            self._shape = self.data.shape # type: ignore
        return self._shape

    @property
    def rows(self) -> int:
        return self.shape[0]

    @property
    def cols(self) -> int:
        return self.shape[1]

    @property
    def channels(self) -> int:
        # Los arreglos de NumPy no tienen atributo .channels
        return self.shape[2] if len(self.shape) > 2 else 1

    @property
    def size(self) -> int:
        return self.data.size # type: ignore

class ArrayBuffer:
    """Contenedor de direcciones en memoria para estructuras de datos en buffer de C"""
    __slots__ = ('_arr_ptr', '_data', '_shape', "_dims", "_dtype")
    def __new__(cls, arr_ptr: int, dims: Optional[int] = None, dtype: Optional[bytes] = None):
        c = sys._getframe(1).f_code # type: ignore
        initializer = c.co_qualname
        if c.co_filename != _FORMATTER_FILE or not initializer.startswith(_FORMATTER_CLASS):
            raise PermissionError("\n"f"[{__class__.__name__.upper()}] SOLO SE PERMITE ACCESO DEL FORMATTER: [{initializer.split('.')[0].upper()}] NO PERMITIDO")
        return super().__new__(cls)

    def __init__(self, arr_ptr: int, dims: Optional[int] = None, dtype: Optional[bytes] = None):
        self._arr_ptr: int = arr_ptr
        self._dims = dims if dims else 2
        self._dtype = dtype if dtype else b"uint8"
        self._data: Optional[np.ndarray[Any, Any]] = None
        self._shape: Optional[Tuple[int, ...]] = None

    @property
    def data(self) -> np.ndarray[Any, Any]:
        if self._data is None:
            if not isinstance(self._arr_ptr, int):  # type: ignore
                raise ValueError("Se requiere 'arr_ptr' o 'data' para obtener el arreglo.")

            self._data = arrays.get_array(self._arr_ptr, self._dtype, self._dims)
            if self._dims == 2 or self._dims == 0:
                self._shape = self._data.shape[:2]
            if self._dims ==3:
                self._shape = self._data.shape

        return self._data

    @property
    def shape(self) -> Tuple[int, ...]:
        if self._shape is None:
            self._shape = self.data.shape
        return self._shape

    @property
    def rows(self) -> int:
        return self.shape[0]

    @property
    def cols(self) -> int:
        return self.shape[1]

    @property
    def depth(self) -> int:
        return self.shape[2]

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self) -> typing.DTypeLike:
        return self.data.dtype
