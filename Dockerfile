# Replication image: "The Sum of Its Parts: Visual Part Segmentation for Inertial
# Parameter Identification of Manipulated Objects" (ICRA 2023). CPU only.
#
#   docker build -t inertial-parts:demo .
#   docker run --rm inertial-parts:demo                  # full demo (Tables II and IV, all 20 objects)
#   docker run --rm -v "$PWD/out:/out" -e OUT_DIR=/out inertial-parts:demo   # keep the results
#
# MOSEK (commercial licence) is replaced by Clarabel, which is shipped with cvxpy.
# ROS is only needed upstream to record a real robot; small stand-in modules satisfy the imports.
FROM python:3.8-slim-bookworm

RUN apt-get -o Acquire::Retries=5 update \
 && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
      build-essential cmake libgl1 libglu1-mesa libgomp1 libglib2.0-0 libx11-6 libopengl0 libegl1 \
      libeigen3-dev libsqlite3-dev \
 && rm -rf /var/lib/apt/lists/*

ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 PIP_NO_CACHE_DIR=1
RUN pip install numpy==1.23.5 scipy==1.9.3 matplotlib==3.6.3 PyYAML==6.0.1
# The code uses old filter names of PyMeshLab (2022.2 still accepts them, 2023.12 does not)
# and the 'points' attribute of Open3D tensor point clouds (0.14.1 stops), hence Python 3.8.
RUN pip install open3d==0.13.0
RUN pip install pymeshlab==2021.10
RUN pip install cvxpy==1.4.4 clarabel==0.7.1 spatialmath-python==1.1.5 \
      pydot==1.4.2 sortedcontainers==2.4.0 numpy==1.23.5

# The wheels of with-respect-to on PyPI hold only the command-line tool, not the
# Python module, so the module is compiled from the source package.
ADD https://files.pythonhosted.org/packages/f5/44/c0d19cda92e7cfa5cd96f86dbb0e5fa170ca681ad00f9e351713d82badff/with_respect_to-0.1.0.tar.gz /tmp/wrt.tar.gz
RUN mkdir /tmp/wrt && tar xzf /tmp/wrt.tar.gz -C /tmp/wrt --strip-components=1 && cd /tmp/wrt \
 && g++ -O2 -std=c++17 -shared -fPIC -I lib/src -I extern/SQLiteCpp/include -I extern/pybind11/include \
      -I /usr/include/eigen3 $(python3-config --includes) \
      python_bindings/src/PythonBindings.cpp lib/src/*.cpp extern/SQLiteCpp/src/*.cpp \
      -o "$(python -c 'import site; print(site.getsitepackages()[0])')/with_respect_to$(python3-config --extension-suffix)" \
      -lsqlite3 -lpthread -ldl \
 && rm -rf /tmp/wrt /tmp/wrt.tar.gz && python -c "import with_respect_to"

WORKDIR /work
COPY . /work
# The committed TetGen build directory holds the authors' own paths: build afresh.
RUN rm -rf warm-started-part-segmentation/tetgen1.6.0/build \
 && cmake -S warm-started-part-segmentation/tetgen1.6.0 -B warm-started-part-segmentation/tetgen1.6.0/build \
 && cmake --build warm-started-part-segmentation/tetgen1.6.0/build -j2

ENV PYTHONPATH=/work/docker/stubs MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
RUN useradd -m demo && chown -R demo:demo /work
USER demo
CMD ["bash", "/work/docker/run_demo.sh"]
