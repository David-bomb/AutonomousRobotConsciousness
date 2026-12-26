@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~dp0"
cl /nologo /std:c++17 /O2 /EHsc /LD /Fo"%TEMP%\e20_learned.obj" learned.cpp /link /OUT:learned.dll /IMPLIB:"%TEMP%\e20_learned.lib" /Brepro
set result=%errorlevel%
popd
exit /b %result%

