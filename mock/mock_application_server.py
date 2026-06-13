import os
import random
import time
import argparse
import bytedlogger
import logging
import bytedmetrics
import traceback
import euler
import euler.base_compat_middleware
from current_thrift import BertServer, IntentRsp, IntentType  # type: ignore # noqa
from base_thrift import BaseResp  # type: ignore # noqa


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-w", "--workers_count", default=1,
                        help="RPC worker num.", type=int)
    args, _ = parser.parse_known_args()
    return args


server = euler.Server(BertServer)


@server.register('GetIntent')
def GetIntent(ctx, req):
    t_begin = time.time()
    try:
        mcli.emit_counter('throughput_reqsum', 1)

        logging.info('-' * 50)
        rsp = IntentRsp()

        Intention_res = 'C'+str(random.choice(list(range(1, 35))))
        rsp.Intention = eval('IntentType.'+Intention_res)

        t_end = time.time()
        mcli.emit_timer('timer_success', int(t_end-t_begin))

        logging.info('req_query: {}'.format(req.query))
        logging.info('Intention: {}'.format(rsp.Intention))
        logging.info("process time: {}".format(t_end-t_begin))

        return rsp
    except Exception:
        logging.info('{0}show_error_msg{0}'.format('-' * 25))
        msg = traceback.format_exc()
        logging.warn('error_msg: {}, error_query: {}'.format(msg, req.query))
        logging.info('-' * 50)

        rsp = IntentRsp()
        baseresp = BaseResp()
        baseresp.StatusMessage = "Mock GetIntent Porcessing Error"
        baseresp.StatusCode = 3
        rsp.BaseResp = baseresp
        t_end = time.time()
        mcli.emit_timer('timer_exception', int(t_end-t_begin))
        return rsp


if __name__ == '__main__':
    bytedlogger.config_default()

    metric_name = os.environ['TCE_PSM'].split('.')[-1]
    mcli = bytedmetrics.Client(prefix='motor_'+metric_name+'_metric')

    args = parse_args()

    server.use(euler.base_compat_middleware.server_middleware)
    server.run('tcp://0.0.0.0:'+args.port, workers_count=args.workers_count)
