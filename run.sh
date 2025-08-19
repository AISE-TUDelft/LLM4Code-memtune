docker run --name ali_mem_tune --rm -it --gpus '"device=2"' -v $(pwd):/home/memtune python:3.8-slim-bullseye /bin/bash
