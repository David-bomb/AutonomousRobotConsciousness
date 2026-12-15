"""Privileged offline training teacher for E52. It never imports an actor or a data bank."""
import ctypes
from pathlib import Path
import weakref


_DLL=ctypes.CDLL(str(Path(__file__).with_name("teacher52.dll")))
_DLL.e52_new.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int,ctypes.c_int]
_DLL.e52_new.restype=ctypes.c_void_p
_DLL.e52_drop.argtypes=[ctypes.c_void_p]
_DLL.e52_drop.restype=None
_DLL.e52_options.argtypes=[ctypes.c_void_p,*([ctypes.c_int]*5),ctypes.POINTER(ctypes.c_int)]
_DLL.e52_options.restype=ctypes.c_int


class Oracle:
    def __init__(self,grid,goal):
        self.grid=tuple(grid)
        self.width=len(self.grid[0]);self.height=len(self.grid)
        if any(len(r)!=self.width or set(r)-set("ABFR.#") for r in self.grid):
            raise ValueError("invalid level grid")
        x,y=goal
        if not (0<=x<self.width and 0<=y<self.height and self.grid[y][x]=="B"):
            raise ValueError("invalid goal")
        self.goal=tuple(goal)
        self._handle=_DLL.e52_new("".join(self.grid).encode("ascii"),self.width,self.height,y*self.width+x)
        if not self._handle:raise MemoryError("failed to create teacher graph")
        self._release=weakref.finalize(self,_DLL.e52_drop,self._handle)

    def options(self,position,fuel,health,steps,limit):
        x,y=position
        if not (0<=x<self.width and 0<=y<self.height and self.grid[y][x]!="#" and tuple(position)!=self.goal):
            raise ValueError("expected a nonterminal road position")
        if not (1<=fuel<=100 and 1<=health<=100 and 0<=steps<limit):
            raise ValueError("expected a running physical state")
        values=(ctypes.c_int*8)()
        if _DLL.e52_options(self._handle,y*self.width+x,fuel,health,steps,limit-steps,values):
            raise RuntimeError("native search did not complete")
        return tuple(values)
