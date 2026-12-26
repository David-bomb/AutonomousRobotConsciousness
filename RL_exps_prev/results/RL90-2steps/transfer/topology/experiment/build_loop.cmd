@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
pushd "%~dp0"
cl /nologo /O2 /EHsc /std:c++17 /LD /DLOOPFIX /DPROBE /DSITE_OUT /DFAMILY /DJOINT /DGUIDED /DCONNECTED /DEXPORT_EXAMPLES topo.cpp /Fe:loopfixed.dll /Fo:loopfixed.obj
set result=%errorlevel%
popd
exit /b %result%







