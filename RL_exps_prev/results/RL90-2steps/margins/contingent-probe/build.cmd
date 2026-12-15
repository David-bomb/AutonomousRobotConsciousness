@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
pushd "%~dp0"
set "module=contingent"
set "audit="
if "%1"=="audit" set "module=group-audit"
if "%1"=="audit" set "audit=/DGROUP_AUDIT"
if "%1"=="precise" set "module=precise"
if "%1"=="precise" set "audit=/DPRECISE /DGROUP_AUDIT"
cl /nologo /O2 /EHsc /std:c++17 /LD /DPROBE /DSITE_OUT /DFAMILY /DJOINT /DGUIDED /DCONNECTED /DEXPORT_EXAMPLES %audit% topo.cpp /Fe:%module%.dll /Fo:%module%.obj
set result=%errorlevel%
popd
exit /b %result%
