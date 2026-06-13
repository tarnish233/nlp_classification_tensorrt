#!/bin/bash

modelpid=$(ps -ef | grep "python3 application_server.py" | grep -v grep | head -1 | awk '{print $2}')
echo $modelpid
kill -9 $modelpid

midpid=$(ps -ef | grep "python3 application_client.py" | grep -v grep | awk '{print $2}')
echo $midpid
kill -9 $midpid