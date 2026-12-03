@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
pushd "%~dp0"
if not exist rebuild-check mkdir rebuild-check
cl /nologo /O2 /EHsc /std:c++17 /LD /DGUIDED /DCONNECTED /DEXPORT_EXAMPLES /DJOINT topo.cpp /Fe:rebuild-check/joint-rebuilt.dll /Fo:rebuild-check/joint.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /std:c++17 /LD /DGUIDED /DCONNECTED /DEXPORT_EXAMPLES /DJOINT /DFAMILY /DSITE_OUT /DPROBE topo.cpp /Fe:rebuild-check/probe-rebuilt.dll /Fo:rebuild-check/probe.obj
set result=%errorlevel%
popd
exit /b %result%
