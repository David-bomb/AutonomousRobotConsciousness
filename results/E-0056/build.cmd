@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /MD /LD "%~dp0solver.cpp" /Fo"%~dp0runs\solver.obj" /link /OUT:"%~dp0solver.dll" /IMPLIB:"%~dp0runs\solver.lib"
exit /b %errorlevel%
