@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0"
cl /nologo /O2 /MT /EHsc /std:c++17 /DRESERVE_SNAPSHOTS /Foreserve_snap.obj /LD reserve.cpp /link /out:reserve_snap.dll
set "code=%errorlevel%"
popd
exit /b %code%
