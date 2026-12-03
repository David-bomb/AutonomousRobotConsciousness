"""Bindings to the fixed, current-observation bridge proposal."""
import ctypes
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
dll=ctypes.CDLL(str(HERE/"bridges.dll"))
D=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
I=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
dll.bridge_predict.argtypes=[ctypes.c_char_p]+[ctypes.c_int]*10+[ctypes.c_double,D]
dll.bridge_predict.restype=None
dll.bridge_toy.argtypes=[ctypes.c_int,ctypes.c_int,I,I,ctypes.c_double,ctypes.c_int,D]
dll.bridge_toy.restype=None
dll.bridge_fixture.argtypes=[I];dll.bridge_fixture.restype=None
STATS=("blocks","orders","ess","marginal_errors","conflict","reserved","break_J","break_M","no_path_J","no_path_M",
       "joint_sensor_J","joint_sensor_M","rasters_J","rasters_M","max_mass_J","max_mass_M","raster_ess_J","raster_ess_M",
       "F_ok_J","R_ok_J","F_ok_M","R_ok_M","too_many_regions","room_zero","witness_zero","order_zero")

def predict(view,goal,target,pi):
    x,y=view.position;w=len(view.memory[0])
    out=np.zeros(58)
    dll.bridge_predict("".join(view.memory).encode(),w,len(view.memory),x,y,goal%w,goal//w,target%w,target//w,
        -1 if view.fuel_distance is None else view.fuel_distance,-1 if view.repair_distance is None else view.repair_distance,pi,out)
    return out[:32].reshape(4,8),dict(zip(STATS,out[32:].tolist()))
