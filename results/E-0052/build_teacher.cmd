@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /MD /LD "%~dp0teacher52.cpp" /Fo"%~dp0teacher52.obj" /link /OUT:"%~dp0teacher52.dll" /IMPLIB:"%~dp0teacher52.lib"
exit /b %errorlevel%
