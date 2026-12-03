@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
pushd "%~dp0"
cl /nologo /Zs /EHsc /std:c++17 topo.cpp
if errorlevel 1 exit /b 1
cl /nologo /Zs /EHsc /std:c++17 /DGUIDED /DCONNECTED /DEXPORT_EXAMPLES /DJOINT /DFAMILY /DSITE_OUT /DPROBE /DLOOPFIX topo.cpp
if errorlevel 1 exit /b 1
cl /nologo /Zs /EHsc /std:c++17 train_routes.cpp
set result=%errorlevel%
popd
exit /b %result%
