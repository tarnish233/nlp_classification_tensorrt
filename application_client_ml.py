import socket
import readline
import time
import thriftpy2
import euler
import os


current_thrift = thriftpy2.load("current.thrift", module_name="current_thrift")
from current_thrift import BertServer, IntentReq, IntentRsp, IntentType


has_slot = False
if hasattr(current_thrift, 'SlotInfo'):
    from current_thrift import SlotType, SlotInfo
    has_slot = True


if os.environ.get('BERNARD_SERVICE_ID'):
    rpc_port = os.environ.get('PORT0')
else:
    rpc_port = os.environ.get('TCE_PRIMARY_PORT')
client = euler.Client(BertServer, 'tcp://0.0.0.0:'+rpc_port)


if __name__ == '__main__':
    for num in range(1000):
        msg = input("Please input your query:\n")
        start = time.time()
        req = IntentReq()
        req.query = msg
        rsp = client.MGetIntent(req)
        end = time.time()

        print('num: ', num)
        print('Intention: ', rsp)
        print('time consuming:', (end-start)/(num+1))
