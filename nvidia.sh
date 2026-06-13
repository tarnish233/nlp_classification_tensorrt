#!/bin/bash

compare_version() {
    if [[ $1 == $2 ]]
    then
        return 0
    fi
    local IFS=.
    local i ver1=($1) ver2=($2)
    # fill empty fields in ver1 with zeros
    for ((i=${#ver1[@]}; i<${#ver2[@]}; i++))
    do
        ver1[i]=0
    done
    for ((i=0; i<${#ver1[@]}; i++))
    do
        if [[ -z ${ver2[i]} ]]
        then
            # fill empty fields in ver2 with zeros
            ver2[i]=0
        fi
        if ((10#${ver1[i]} > 10#${ver2[i]}))
        then
            return 1
        fi
        if ((10#${ver1[i]} < 10#${ver2[i]}))
        then
            return 2
        fi
    done
    return 0
}

# Do not enable forward compatibility mode universally; cleanup env var in old Docker images
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | sed -e 's/:\/opt\/tiger\/cuda\/compat//')

DRIVER_VERSION=$(nvidia-smi | grep -Po "CUDA Version: \K([0-9]{1,}\.)+[0-9]{1,}")
TOOLKIT_VERSION=$(nvcc --version | grep -Po "release \K([0-9]{1,}\.)+[0-9]{1,}")

echo "CUDA driver version: $DRIVER_VERSION"
echo "CUDA toolkit version: $TOOLKIT_VERSION"

compare_version $DRIVER_VERSION $TOOLKIT_VERSION
case $? in
    2)
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${CUDA_HOME}/compat"
        echo "Driver version is lower than toolkit version, using compatibility mode"
        ;;
    *)
        ;;
esac