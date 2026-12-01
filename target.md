# Migrate Raytracing Project to GPU
As the title says, we are going to migrate this project to GPU (without utilizing existing raytracing library).

## Structure
The overall description is in [README.md](README.md), and the structure would be like:
- example.c calls functions in pathTracing.c
- pathTracing.c initialize worker threads to render a picture
- main rendering logic is in render.c, it combines BSDF, NEE, SSS, etc.

## Target
We will change example.c later to adapt other testcases, so you should change other files under src.
This machine is a macbook, which means there are no nvcc or CUDA to use locally. I will upload it to other machine that with H100 for you after you finish.

## Restriction
Ask me before doing any destructive operations like rm, dd, etc. Feel free to ask me about the details of this project.