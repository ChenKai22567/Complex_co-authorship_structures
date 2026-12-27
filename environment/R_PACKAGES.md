# Valued ERGM environment

Use 64-bit R 4.3.1 and the [stage 08 commands](../reproducibility/code/08_ergm/README.md). The archived tables and figures require no compiler.

| Task | Dependencies |
|---|---|
| Check and tables | data.table 1.16.0, igraph 2.1.4, Matrix 1.6-1.1 |
| Feature reconstruction | Same packages. Optional text processing uses stringi 1.7.12 and SnowballC 0.7.1 |
| Figures | grid, ragg 1.2.7 and Arial |
| Sampler, estimation and likelihood | network 1.19.0, coda 0.19-4.1, digest 0.6.33, ergm 4.8.1, C++17 |

The confidence calculation uses two internal ergm 4.8.1 functions. On Windows use MSVC x64 Build Tools with a Windows SDK, or matching Rtools. On Unix-like systems install R development tools, make and a C++17 compiler.
