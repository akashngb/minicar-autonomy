# Dev/CI image: ROS 2 Jazzy + the Python deps of minicar_core.
#   docker build -t minicar -f docker/Dockerfile .
#   docker run --rm -it -v $PWD:/ws/src/minicar-autonomy -w /ws minicar bash
FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-pip python3-scipy python3-hypothesis python3-pytest python3-yaml \
    && rm -rf /var/lib/apt/lists/*
# OpenCV >= 4.7 for the ArucoDetector API; < 4.12 to stay on NumPy 1.x (Ubuntu 24.04's NumPy).
RUN pip3 install --break-system-packages "opencv-python-headless>=4.8,<4.12"
