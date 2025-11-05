WORKSPACE_DIR := /workspace
GPUDRIVE_DIR := $(WORKSPACE_DIR)/external/gpudrive

# Function that builds the gpudrive code
gpudrive_build:
	mkdir -p .cache
	$(MAKE) -C ${GPUDRIVE_DIR} gpudrive_build WORKSPACE_DIR=${GPUDRIVE_DIR}

# download carla into externals/carla directory
download_carla:
	wget https://tiny.carla.org/carla-0-9-16-linux
	tar -xzf carla-0-9-16-linux.tar.gz -C ${WORKSPACE_DIR}/external/carla
	rm carla-0-9-16-linux.tar.gz
	ln -s ${WORKSPACE_DIR}/external/carla/CarlaUE4/CarlaUE4.sh ${WORKSPACE_DIR}/external/carla/CarlaUE4.sh


# Function that installs
dev_setup:
	pip install pre-commit
	pre-commit install --install-hooks

# Function that runs the docker run command
# TODO(ON): I have to add `-` `--runtime nvidia \` to the docker run command to use the GPU in the container.
# may be solvable by fixing nvidia container toolkit.
docker_run:
	docker run --gpus all -it --rm --shm-size=20G \
		-v ${PWD}:/workspace \
		-v ${CARLA_ROOT}:/carla \
		--network host \
		rl-pipeline-dev:latest \
		/bin/bash

# Function that builds the docker image
docker_build:
	DOCKER_BUILDKIT=1 docker build --build-arg USE_CUDA=true --tag rl-pipeline-dev:latest .
