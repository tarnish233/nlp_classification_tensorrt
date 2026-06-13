import socket
import readline

import euler
from current_thrift import BertServer, IntentReq, IntentRsp, IntentType
client = euler.Client(BertServer, 'tcp://0.0.0.0:1234')

import time
if __name__ == '__main__':
    start = time.time()

    for num in range(10):
        # msg = input("Please input your query:\n")
        msg = "奔驰amg 50和宝马x3哪个更值得买"

        req = IntentReq()
        req.query = msg
        rsp = client.GetIntent(req)

        end = time.time()
        print('num: ', num)
        print('Intention: ', rsp.Intention)
        print('time consuming:', (end-start)/(num+1))