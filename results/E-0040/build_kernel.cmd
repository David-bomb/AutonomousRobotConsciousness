@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /MD /LD "%~dp0path_kernel.cpp" /Fo"%~dp0runs\path_kernel.obj" /link /OUT:"%~dp0path_kernel.dll" /IMPLIB:"%~dp0runs\path_kernel.lib"
exit /b %errorlevel%
