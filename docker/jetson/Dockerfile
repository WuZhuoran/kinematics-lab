# Kinematics Lab runtime for the Jetson Orin Nano on JetPack 7 (decision 0008).
#
# Build on the Jetson from the repository root:
#   scripts/jetson/kinlab-docker.sh build
#
# The base image provides Python 3.12 and CUDA builds of PyTorch and TensorRT.
# Its PyTorch is compiled against NumPy 1.x, so the image pins torch,
# torchvision and NumPy to the base image's versions for every pip install.
# The digest pins the exact image, because a tag can be moved.
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.08-py3@sha256:ace9a848c0ae543317e3c4763b6b4248961c47902625abfe3c77a0fb931c50fb
FROM ${BASE_IMAGE}

# OpenCV's wheels need X client libraries, which the base image leaves out;
# libsm6 is for its windows.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libsm6 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# OpenCV 4.12 and newer require NumPy 2, so stay on 4.11.
RUN pip list --format=freeze | grep -iE '^(torch|torchvision|numpy)==' > /etc/pip/kinlab-constraints.txt \
    && echo 'opencv-python<4.12' >> /etc/pip/kinlab-constraints.txt
ENV PIP_CONSTRAINT=/etc/pip/kinlab-constraints.txt \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace/kinematics-lab
COPY pyproject.toml README.md LICENSE ./
COPY kinematics_lab ./kinematics_lab

# An editable install, so a repository mounted over this directory is used as is.
# rtmlib also requires opencv-contrib-python, which would replace opencv-python's
# cv2; rtmlib only uses core OpenCV, so install it without dependencies.
RUN pip install -e ".[yolo]" "pytest>=8" \
    && pip install --no-deps "rtmlib>=0.0.16" \
    && pip install "onnxruntime>=1.23" tqdm \
    && python -c "import cv2, numpy, torch, ultralytics, rtmlib, onnxruntime, kinematics_lab; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cv2', cv2.__version__)"

# Ultralytics would otherwise pip-install missing packages at run time.
ENV KINLAB_MODELS_DIR=/data/models \
    YOLO_AUTOINSTALL=false
