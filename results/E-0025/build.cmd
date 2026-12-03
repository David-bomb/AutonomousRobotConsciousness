@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~dp0"
cl /nologo /std:c++17 /O2 /EHsc /LD /Fo"%TEMP%\e25_lattice.obj" lattice.cpp /link /OUT:lattice.dll /IMPLIB:"%TEMP%\e25_lattice.lib" /Brepro
set result=%errorlevel%
popd
exit /b %result%
