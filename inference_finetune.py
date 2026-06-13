import ctypes
import argparse
import numpy as np
import tensorrt as trt
import pycuda.autoinit
import pycuda.driver as cuda
import helpers_finetune.tokenization as tokenization
import helpers_finetune.data_processing as dp
import logging


class TensorRTModel():
    def __init__(self, engine, batch_size, vocab_file, sequence_length, path, del_words, reserver_words, multi_classification=False):
        TRT_LOGGER = trt.Logger(trt.Logger.INFO)
        self.tokenizer = tokenization.FullTokenizer(vocab_file=vocab_file, do_lower_case=True, del_words=del_words, reserver_words=reserver_words)
        self.max_seq_length = 128
        self.batch_size = batch_size
        self.multi_classification = multi_classification

        if self.multi_classification:
            _ner_label_num, _nerlabel2id, self.nerid2label, _class_label_num, _classlabel2id, self.multiclassid2label = dp.init_predict_var(path, self.multi_classification)
        else:
            _ner_label_num, _nerlabel2id, self.nerid2label, _class_label_num, _classlabel2id, self.classid2label = dp.init_predict_var(path)

        # Import necessary plugins for BERT TensorRT
        handle = ctypes.CDLL("libnvinfer_plugin.so", mode=ctypes.RTLD_GLOBAL)
        if not handle:
            raise RuntimeError("Could not load plugin library. Is `libnvinfer_plugin.so` on your LD_LIBRARY_PATH?")

        # The first self.context created will use the 0th profile. A new self.context must be created
        # for each additional profile needed. Here, we only use batch size 1, thus we only need the first profile.
        f = open(engine, 'rb')
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(f.read())
        self.context = engine.create_execution_context()

        # select engine profile
        selected_profile = -1
        num_binding_per_profile = engine.num_bindings // engine.num_optimization_profiles
        for idx in range(engine.num_optimization_profiles):
            profile_shape = engine.get_profile_shape(profile_index=idx, binding=idx * num_binding_per_profile)
            if profile_shape[0][1] <= self.batch_size and profile_shape[2][1] >= self.batch_size and profile_shape[0][0] <= self.max_seq_length and profile_shape[2][0] >= self.max_seq_length:
                selected_profile = idx
                break
        if selected_profile == -1:
            raise RuntimeError("Could not find any profile that can run batch size {}.".format(self.batch_size))

        self.context.active_optimization_profile = selected_profile
        self.binding_idx_offset = selected_profile * num_binding_per_profile

        # Specify input shapes. These must be within the min/max bounds of the active profile
        # Note that input shapes can be specified on a per-inference basis, but in this case, we only have a single shape.
        input_shape = (self.max_seq_length, self.batch_size)
        input_nbytes = trt.volume(input_shape) * trt.int32.itemsize
        for binding in range(3):
            self.context.set_binding_shape(self.binding_idx_offset + binding, input_shape)
        assert self.context.all_binding_shapes_specified

        # Create a self.stream in which to copy inputs/outputs and run inference.
        self.stream = cuda.Stream()

        # Allocate device memory for inputs.
        self.d_inputs = [cuda.mem_alloc(input_nbytes) for binding in range(3)]

        # Allocate output buffer by querying the size from the self.context. This may be different for different input shapes.
        self.h_output_ner = cuda.pagelocked_empty(tuple(self.context.get_binding_shape(self.binding_idx_offset + 3)), dtype=np.float32)
        self.d_output_ner = cuda.mem_alloc(self.h_output_ner.nbytes)

        self.h_output_intention = cuda.pagelocked_empty(tuple(self.context.get_binding_shape(self.binding_idx_offset + 4)), dtype=np.float32)
        self.d_output_intention = cuda.mem_alloc(self.h_output_intention.nbytes)

    def inference(self, feature):
        # Copy inputs
        input_ids_batch = np.dstack([feature.input_ids] * self.batch_size).squeeze()
        segment_ids_batch = np.dstack([feature.segment_ids] * self.batch_size).squeeze()
        input_mask_batch = np.dstack([feature.input_mask] * self.batch_size).squeeze()

        # input_ids = cuda.register_host_memory(np.ascontiguousarray(input_ids_batch.ravel()))
        # segment_ids = cuda.register_host_memory(np.ascontiguousarray(segment_ids_batch.ravel()))
        # input_mask = cuda.register_host_memory(np.ascontiguousarray(input_mask_batch.ravel()))

        input_ids = np.ascontiguousarray(input_ids_batch.ravel())
        segment_ids = np.ascontiguousarray(segment_ids_batch.ravel())
        input_mask = np.ascontiguousarray(input_mask_batch.ravel())

        cuda.memcpy_htod_async(self.d_inputs[0], input_ids, self.stream)
        cuda.memcpy_htod_async(self.d_inputs[1], segment_ids, self.stream)
        cuda.memcpy_htod_async(self.d_inputs[2], input_mask, self.stream)

        # Run inference
        self.context.execute_async_v2(bindings=[0 for i in range(self.binding_idx_offset)] + [int(d_inp) for d_inp in self.d_inputs] + [int(self.d_output_ner), int(self.d_output_intention)], stream_handle=self.stream.handle)
        # Synchronize the self.stream
        self.stream.synchronize()

        # Transfer predictions back from GPU
        cuda.memcpy_dtoh_async(self.h_output_ner, self.d_output_ner, self.stream)
        cuda.memcpy_dtoh_async(self.h_output_intention, self.d_output_intention, self.stream)
        self.stream.synchronize()

        # Only retrieve and post-process the first batch
        # print('host outputs:', self.h_output_ner.shape, self.h_output_intention.shape)
        batch_ner = self.h_output_ner[0]
        # print('batch_ner shape:', batch_ner.shape)
        batch_intention = self.h_output_intention[0]
        # print('batch_intention shape:', batch_intention.shape)

        batch_ner = np.array(batch_ner.squeeze())
        batch_intention = np.array(batch_intention.squeeze())

        return batch_ner, batch_intention

    def question_features(self, example):
        return dp.convert_example_to_features(example, self.max_seq_length, self.tokenizer)

    def run_inference(self, query):
        feature = self.question_features(query)

        batch_ner, batch_intention = self.inference(feature)

        query_length = len(query)

        if self.multi_classification:
            ner_res, intention_res = dp.get_multi_predictions(
                batch_ner, batch_intention, query_length,
                self.nerid2label, self.multiclassid2label)
        else:
            ner_res, intention_res = dp.get_predictions(
                batch_ner, batch_intention, query_length,
                self.nerid2label, self.classid2label)

        logging.info('model medium intention: {}'.format(intention_res))
        logging.info('model medium ner: {}'.format(ner_res))
        return ner_res, intention_res


def parse_args_for_test():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-e', '--engine', help='Path to BERT TensorRT engine')
    parser.add_argument('-v', '--vocab_file', help='vocab file path')
    parser.add_argument('-p', '--path', help='Path to .pkl file')
    parser.add_argument('--del_words', nargs='+', default=[], help='del_words')
    parser.add_argument('--reserver_words', nargs='+', default=[],
                        help='del_words')
    parser.add_argument('-mp', '--multi_classification', default=False,
                        help='True for multiclassification')
    args, _ = parser.parse_known_args()
    return args


if __name__ == '__main__':
    args = parse_args_for_test()
    trt_model = TensorRTModel(args.engine, 1, args.vocab_file, 128, args.path, args.del_words, args.reserver_words, args.multi_classification)
    while True:
        req_query = input('input:')
        ner_res, intention_res = trt_model.run_inference(req_query)
        print(ner_res, intention_res)
        break
