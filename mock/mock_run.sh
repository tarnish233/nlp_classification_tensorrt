#!/bin/bash

THRIFT=call_intention.thrift

mv ../service_rpc_idl/motor/nlp/${THRIFT} current.thrift
mv ../service_rpc_idl/motor/nlp/base.thrift base.thrift

python3 mock_application_server.py