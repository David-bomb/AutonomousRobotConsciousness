@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
pushd "%~dp0"
cl /nologo /O2 /EHsc /std:c++17 /LD /DMISSION beliefs.cpp /Fe:mission_beliefs.dll /Fo:mission_beliefs.obj
set result=%errorlevel%
popd
exit /b %result%

