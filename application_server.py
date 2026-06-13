import os
import time
import argparse
import emoji
import logging
import traceback
import thriftpy2
import euler
import euler.base_compat_middleware
import bytedmetrics
import bytedlogger
from helpers_finetune.tokenization import BasicTokenizer


base_thrift = thriftpy2.load("base.thrift", module_name="base_thrift")
from base_thrift import BaseResp  # type: ignore # noqa: E402

current_thrift = thriftpy2.load("current.thrift", module_name="current_thrift")
from current_thrift import BertServer, IntentRsp, IntentType  # type: ignore # noqa

if hasattr(current_thrift, 'MIntentRsp'):
    from current_thrift import MIntentRsp  # type: ignore

has_slot = False
if hasattr(current_thrift, 'SlotInfo'):
    from current_thrift import SlotType, SlotInfo  # type: ignore # noqa: F401
    has_slot = True


def preprocess(req_query, del_words, reserver_words):
    # rm space, 注释这句会使用空格，tokenizer已经修改为不去除空格和小数点
    req_query = req_query.replace(' ', '')

    # 对传入的字符串进行处理，消除杂乱符号: ' ', !, &
    bt = BasicTokenizer(del_words=del_words, reserver_words=reserver_words)
    _query = []
    for t in list(req_query):
        if len(emoji.demojize(t)) != 1:
            continue
        _query.extend(bt.tokenize(t))

    req_query = ''.join(_query)

    # 限制query长度
    if len(req_query) >= 100:
        logging.info("Query is too long, cut part of query",
                     extra={'tags': {'query': req_query}})
        req_query = req_query[:100]

    return req_query


def tmpSlotInfoFn(tmpterm, prelabel):
    if not has_slot:
        return None
    tmpSlotInfo = SlotInfo()
    tmpSlotInfo.term = tmpterm
    tmpSlotInfo.slot = eval('SlotType.'+prelabel[2:])
    return tmpSlotInfo


def postprocess(ner_res, req_query):
    # rm [CLS]
    ans = ner_res[1:]
    query = list(req_query)

    tmpterm = ''
    tmptermlist = []
    tmpslotlist = []
    prelabel = ans[0]

    # 如果model分词最后一个字符为B-CAR会被舍弃
    for i in range(len(ans)):
        if ans[i][0] == 'B':
            if i != 0:
                tmptermlist.append(tmpterm)
                if 'O' != prelabel and i != 0:
                    tmpslotlist.append(tmpSlotInfoFn(tmpterm, prelabel))

            tmpterm = ''
            tmpterm += query[i]
            prelabel = ans[i]
            if i == len(query)-1:
                tmpslotlist.append(tmpSlotInfoFn(tmpterm, prelabel))
                tmptermlist.append(tmpterm)
        elif ans[i][0] == 'I':
            if ans[i][2:] == prelabel[2:]:
                tmpterm += query[i]
                prelabel = ans[i]
            if ans[i][2:] != prelabel[2:]:
                if 'O' not in prelabel:
                    tmpslotlist.append(tmpSlotInfoFn(tmpterm, prelabel))

                tmptermlist.append(tmpterm)
                tmpterm = ''
                tmpterm += query[i]
                prelabel = ans[i]
            if i == len(query)-1:
                tmptermlist.append(tmpterm)
                tmpslotlist.append(tmpSlotInfoFn(tmpterm, prelabel))
        else:
            if 'O' != prelabel:
                tmptermlist.append(tmpterm)
                tmpslotlist.append(tmpSlotInfoFn(tmpterm, prelabel))

                tmpterm = ''
                tmpterm += query[i]
                prelabel = ans[i]
                if i == len(query)-1:
                    tmptermlist.append(tmpterm)
                continue
            else:
                tmpterm += query[i]
                prelabel = ans[i]
            if i == len(query)-1:
                tmptermlist.append(tmpterm)

    return tmptermlist, tmpslotlist


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-e', '--engine', help='Path to BERT TensorRT engine')
    parser.add_argument('-v', '--vocab_file', help='vocab file path')
    parser.add_argument('-p', '--path', help='Path to .pkl file')
    parser.add_argument('-po', '--port', help='PORT NUM')
    parser.add_argument("-w", "--workers_count", default=1,
                        help="RPC worker num.", type=int)
    parser.add_argument('--del_words', nargs='+', default=[], help='del_words')
    parser.add_argument('--reserver_words', nargs='+', default=[],
                        help='del_words')
    parser.add_argument('-mp', '--multiprediction', default=False,
                        help='True for multiclassification')
    args, _ = parser.parse_known_args()

    if args.multiprediction == 'True':
        args.multiprediction = True
    elif args.multiprediction == 'False':
        args.multiprediction = False
    else:
        raise ValueError('use `True` or `False` for -mp/--multiprediction')

    return args


def load_model():
    global trt_model
    from inference_finetune import TensorRTModel
    trt_model = TensorRTModel(args.engine, 1, args.vocab_file, 128, args.path,
                              args.del_words, args.reserver_words,
                              args.multiprediction)


trt_model = None
server = euler.Server(BertServer, post_fork_callback=load_model)


@server.register('GetIntent')
def GetIntent(ctx, req):
    t_begin = time.time()
    try:
        logging.info('-' * 50)
        mcli.emit_counter('throughput_reqsum', 1)

        req_query = preprocess(req.query, args.del_words, args.reserver_words)
        logging.info('req_query: {}'.format(req_query))
        rsp = IntentRsp()

        ner_res, intention_res = trt_model.run_inference(req_query)  # type: ignore

        try:
            rsp_termlist, rsp_slotlist = postprocess(ner_res, req_query)
        except Exception:
            logging.warn(traceback.format_exc())
            rsp_termlist, rsp_slotlist = [req_query], []

        if hasattr(rsp, 'TermList'):
            rsp.TermList = rsp_termlist
            logging.info('Term List: {}'.format(rsp.TermList))

        if hasattr(rsp, 'SlotList'):
            rsp.SlotList = rsp_slotlist
            logging.info('Slot List: {}'.format(rsp.SlotList))

        if hasattr(rsp, 'Intention'):
            rsp.Intention = eval('IntentType.'+intention_res)
            logging.info('Intention: {}'.format(rsp.Intention))

        # decide if ues rules intention res
        if has_model_rules:
            if hasattr(rsp, 'TermList'):
                rules_term_list, term_flag, term_use_model_res = term_model_rules(req.query, rsp.TermList)
                if term_flag:
                    logging.info("TermList hit rules.")
                    if term_use_model_res:
                        rsp.TermList += rules_term_list
                    else:
                        rsp.TermList = rules_term_list

            if hasattr(rsp, 'SlotList'):
                rules_slot_list, ner_flag, ner_use_model_res = slot_model_rules(req.query, rsp.SlotList)
                if ner_flag:
                    logging.info("SlotList hit rules.")
                    rules_slots_res = []
                    for slot in rules_slot_list:
                        ner_term = slot[0]
                        ner_class = slot[1]
                        rules_slots_res.append(tmpSlotInfoFn(ner_term, ner_class))

                    if ner_use_model_res:
                        rsp.SlotList += rules_slots_res
                    else:
                        rsp.SlotList = rules_slots_res

            if hasattr(rsp, 'Intention'):
                rules_intention, intention_flag, _ = intent_model_rules(req.query, rsp.Intention)
                if intention_flag:
                    logging.info("Intention hit rules.")
                    rsp.Intention = eval('IntentType.'+rules_intention)

        t_end = time.time()
        mcli.emit_timer('timer_success', int(t_end-t_begin))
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
        baseresp.StatusMessage = "GetIntent Porcessing Error"
        baseresp.StatusCode = 3
        rsp.BaseResp = baseresp
        t_end = time.time()
        mcli.emit_timer('timer_exception', int(t_end-t_begin))
        return rsp


@server.register('MGetIntent')
def MGetIntent(ctx, req):
    t_begin = time.time()
    try:
        logging.info('-' * 50)
        mcli.emit_counter('throughput_reqsum', 1)

        req_query = preprocess(req.query, args.del_words, args.reserver_words)
        logging.info('req_query: {}'.format(req_query))
        rsp = MIntentRsp()

        # get model ner & intention res
        ner_res, intention_res = trt_model.run_inference(req_query)  # type: ignore

        try:
            rsp_termlist, rsp_slotlist = postprocess(ner_res, req_query)
        except Exception:
            logging.warn(traceback.format_exc())
            rsp_termlist, rsp_slotlist = [req_query], []

        if hasattr(rsp, 'TermList'):
            rsp.TermList = rsp_termlist
            logging.info('Term List: {}'.format(rsp.TermList))

        if hasattr(rsp, 'SlotList'):
            rsp.SlotList = rsp_slotlist
            logging.info('Slot List: {}'.format(rsp.SlotList))

        if hasattr(rsp, 'IntentionList'):
            rsp.IntentionList = []
            for intent in intention_res:
                rsp.IntentionList.append(eval('IntentType.'+intent))
            logging.info('IntentionList: {}'.format(rsp.IntentionList))

        if has_model_rules:
            logging.info('has_model_rules.')
            if hasattr(rsp, 'TermList'):
                rules_term_list, term_flag, term_use_model_res = term_model_rules(req_query, rsp.TermList)
                if term_flag:
                    logging.info("TermList hit rules.")
                    if term_use_model_res:
                        rsp.TermList += rules_term_list
                    else:
                        rsp.TermList = rules_term_list

            if hasattr(rsp, 'SlotList'):
                rules_slot_list, ner_flag, ner_use_model_res = slot_model_rules(req_query, rsp.SlotList)
                if ner_flag:
                    logging.info("SlotList hit rules.")
                    rules_slots_res = []
                    for slot in rules_slot_list:
                        ner_term = slot[0]
                        ner_class = slot[1]
                        rules_slots_res.append(tmpSlotInfoFn(ner_term, ner_class))

                    if ner_use_model_res:
                        rsp.SlotList += rules_slots_res
                    else:
                        rsp.SlotList = rules_slots_res

            if hasattr(rsp, 'IntentionList'):
                rules_intention, intention_flag, intent_use_model_res = intent_model_rules(req_query, rsp.IntentionList)
                if intention_flag:
                    logging.info("IntentionList hit rules.")
                    if intent_use_model_res:
                        for r_i in rules_intention:
                            rsp.IntentionList.append(eval('IntentType.'+r_i))
                    else:
                        tmp = []
                        for r_i in rules_intention:
                            tmp.append(eval('IntentType.'+r_i))
                        rsp.IntentionList = tmp

        t_end = time.time()
        mcli.emit_timer('timer_success', int(t_end-t_begin))
        logging.info('IntentionList: {}'.format(rsp.IntentionList))
        logging.info("process time: {}".format(t_end-t_begin))

        return rsp
    except Exception:
        logging.info('{0}show_error_msg{0}'.format('-' * 25))
        msg = traceback.format_exc()
        logging.warn('error_msg: {}, error_query: {}'.format(msg, req.query))
        logging.info('-' * 50)

        rsp = MIntentRsp()
        baseresp = BaseResp()
        baseresp.StatusMessage = " MGetIntent Porcessing Error"
        baseresp.StatusCode = 3
        rsp.BaseResp = baseresp
        t_end = time.time()
        mcli.emit_timer('timer_exception', int(t_end-t_begin))
        return rsp


if __name__ == '__main__':
    bytedlogger.config_default()

    # rule intervene
    try:
        from rules import intent_model_rules  # type: ignore
        from rules import slot_model_rules  # type: ignore
        from rules import term_model_rules  # type: ignore
        has_model_rules = True
    except Exception:
        has_model_rules = False

    metric_name = os.environ['TCE_PSM'].split('.')[-1]
    mcli = bytedmetrics.Client(prefix='motor_'+metric_name+'_metric')

    args = parse_args()

    server.use(euler.base_compat_middleware.server_middleware)
    server.run('tcp://0.0.0.0:'+args.port, workers_count=args.workers_count)
