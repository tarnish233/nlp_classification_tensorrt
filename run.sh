#!/bin/bash

chmod 777 nvidia.sh
source nvidia.sh

# model configuration
CHECKPOINT_DIR=im_bot_d0627_badcase_batch64_epoch6
CHECKPOINT_STEP=9466
MULTIPREDICTION=False
MODEL_RULES=saas_im_bot
THRIFT=saas_im_bot.thrift
VOCAB=vocab.txt

if [ ${MULTIPREDICTION} = 'True' ]; then
    echo 'RUN MULTI-PREDICTION.'
    python2 tos_tools/get.py --obj_name=bert_ner_checkpoint/${CHECKPOINT_DIR}/multiclasslabel2id.pkl --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
else
    echo 'RUN NORMAL-PREDICTION.'
    python2 tos_tools/get.py --obj_name=bert_ner_checkpoint/${CHECKPOINT_DIR}/classlabel2id.pkl --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
fi
sleep 1
python2 tos_tools/get.py --obj_name=bert_ner_checkpoint/${CHECKPOINT_DIR}/nerlabel2id.pkl --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
sleep 1

python2 tos_tools/get.py --obj_name=bert_ner_checkpoint/${CHECKPOINT_DIR}/model.ckpt-${CHECKPOINT_STEP}.data-00000-of-00001 --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
sleep 1
python2 tos_tools/get.py --obj_name=bert_ner_checkpoint/${CHECKPOINT_DIR}/model.ckpt-${CHECKPOINT_STEP}.index --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
sleep 1
python2 tos_tools/get.py --obj_name=bert_ner_checkpoint/${CHECKPOINT_DIR}/model.ckpt-${CHECKPOINT_STEP}.meta --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
sleep 1

python2 tos_tools/get.py --obj_name=chinese_L-12_H-768_A-12/bert_config.json --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
sleep 1
python2 tos_tools/get.py --obj_name=chinese_L-12_H-768_A-12/vocab.txt --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
sleep 1
python2 tos_tools/get.py --obj_name=chinese_L-12_H-768_A-12/vocab_with_space.txt --save_dir=models/fine-tuned/${CHECKPOINT_DIR}
sleep 1

mv service_rpc_idl/motor/nlp/${THRIFT} current.thrift
mv service_rpc_idl/motor/nlp/base.thrift base.thrift

# choose right rules file for different BERT type service
mv nlp_classification_rules/${MODEL_RULES}/${MODEL_RULES}.py rules.py

# build TensorRT engine
mkdir engines

python3 builder_finetune.py \
-mp ${MULTIPREDICTION} \
-m models/fine-tuned/${CHECKPOINT_DIR}/model.ckpt-${CHECKPOINT_STEP} \
-o engines/bert_large_128.engine \
-b 1 \
-s 128 \
-f \
-c models/fine-tuned/${CHECKPOINT_DIR} \
-v models/fine-tuned/${CHECKPOINT_DIR}/${VOCAB}

# run rpc server
if [ ${BERNARD_SERVICE_ID} ]; then
    THE_RPC_PORT=${PORT0}
    echo 'RUN ON BERNARD.'
else
    THE_RPC_PORT=${TCE_PRIMARY_PORT}
    echo 'RUN ON TCE.'
fi

python3 application_server.py \
-mp ${MULTIPREDICTION} \
-e engines/bert_large_128.engine \
-v models/fine-tuned/${CHECKPOINT_DIR}/${VOCAB} \
-p models/fine-tuned/${CHECKPOINT_DIR} \
-po ${THE_RPC_PORT}
