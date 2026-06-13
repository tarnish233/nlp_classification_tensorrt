import collections
import numpy as np
import pickle
import os


def convert_example_to_features(example, max_seq_length, tokenizer):
    tokens = []
    ntokens = []
    segment_ids = []

    _Feature = collections.namedtuple(
            "Feature",
            ["input_ids", "input_mask", "segment_ids", "tokens"])

    textlist = list(example)

    for i, word in enumerate(textlist):
        token = tokenizer.tokenize(word)
        tokens.extend(token)

    if len(tokens) >= max_seq_length - 1:
        tokens = tokens[0:(max_seq_length - 2)]

    ntokens.append("[CLS]")
    segment_ids.append(0)
    for i, token in enumerate(tokens):
        ntokens.append(token)
        segment_ids.append(0)
    ntokens.append("[SEP]")
    segment_ids.append(0)

    # 拼接成完整的query: “[CLS] 奔 驰 价 格 [SEP]” 后统一转化为数字id
    input_ids = tokenizer.convert_tokens_to_ids(ntokens)
    input_mask = [1] * len(input_ids)

    while len(input_ids) < max_seq_length:
        # 代表输入的[PAD],为了方便直接变成0
        input_ids.append(0)
        input_mask.append(0)
        segment_ids.append(0)

        # 此处也是0，但是意义于上边不同，这个是label的id标识
        ntokens.append("[PAD]")

    assert len(input_ids) == max_seq_length
    assert len(input_mask) == max_seq_length
    assert len(segment_ids) == max_seq_length
    assert len(ntokens) == max_seq_length

    def create_int_feature(values):
        feature = np.asarray(values, dtype=np.int32, order=None)
        return feature

    return _Feature(input_ids=create_int_feature(input_ids),
                    input_mask=create_int_feature(input_mask),
                    segment_ids=create_int_feature(segment_ids),
                    tokens=ntokens
                    )


def init_predict_var(path, multi_classification=False):
    # For NER id2label
    ner_label_list_file = os.path.join(path, 'nerlabel2id.pkl')
    f = open(ner_label_list_file, 'rb')
    nerlabel2id = pickle.load(f)
    nerid2label = {value: key for key, value in nerlabel2id.items()}
    ner_label_num = len(nerlabel2id)

    if multi_classification:
        class_label_list_file = os.path.join(path, 'multiclasslabel2id.pkl')
    else:
        class_label_list_file = os.path.join(path, 'classlabel2id.pkl')

    f = open(class_label_list_file, 'rb')
    classlabel2id = pickle.load(f)
    classid2label = {value: key for key, value in classlabel2id.items()}
    class_label_num = len(classlabel2id)

    # print(ner_label_num, nerlabel2id, nerid2label)
    # print(class_label_num, classlabel2id, classid2label)
    return ner_label_num, nerlabel2id, nerid2label, class_label_num, classlabel2id, classid2label


def get_predictions(batch_ner, batch_intention, query_length, nerid2label, classid2label):
    ner_res = [nerid2label[np.argmax(token)] for token in batch_ner[:(query_length+1)]]
    intention_res = classid2label[np.argmax(batch_intention)]
    return ner_res, intention_res


def get_multi_predictions(batch_ner, batch_intention, query_length, nerid2label, classid2label, threshold=-8.0):
    ner_res = [nerid2label[np.argmax(token)] for token in batch_ner[:(query_length+1)]]

    intention_res = []
    for i in range(len(batch_intention)):
        if batch_intention[i] >= threshold:
            print(classid2label[i], batch_intention[i])
            intention_res.append(classid2label[i])

    return ner_res, intention_res


if __name__ == "__main__":
    # test
    path = '/opt/tiger/startbash/models/fine-tuned/bert_checkpoint_choose2buy_d1113'
    init_predict_var(path)
