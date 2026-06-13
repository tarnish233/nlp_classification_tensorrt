import time
import ctypes
import argparse
import numpy as np
import tensorrt as trt
import pycuda.autoinit
import pycuda.driver as cuda
import helpers_finetune.tokenization as tokenization
import helpers_finetune.data_processing as dp

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-e', '--engine', help='Path to BERT TensorRT engine')
    parser.add_argument('-q', '--query', help='input query')
    parser.add_argument("-b", "--batch-size", default=1, help="Batch size for inference.", type=int)
    parser.add_argument('-v', '--vocab-file', help='Path to file containing entire understandable vocab')
    parser.add_argument('-s', '--sequence-length', help='The sequence length to use. Defaults to 128', default=128, type=int)
    args, _ = parser.parse_known_args()
    return args


if __name__ == '__main__':
    args = parse_args()

    # query = input("Query is: ")
    query = args.query
    tokenizer = tokenization.FullTokenizer(vocab_file=args.vocab_file, do_lower_case=True)
    max_seq_length = 128

    def question_features(example):
        return dp.convert_example_to_features(example, max_seq_length, tokenizer)

    # Import necessary plugins for BERT TensorRT
    handle = ctypes.CDLL("libnvinfer_plugin.so", mode=ctypes.RTLD_GLOBAL)
    if not handle:
        raise RuntimeError("Could not load plugin library. Is `libnvinfer_plugin.so` on your LD_LIBRARY_PATH?")

    # The first context created will use the 0th profile. A new context must be created
    # for each additional profile needed. Here, we only use batch size 1, thus we only need the first profile.
    with open(args.engine, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime, runtime.deserialize_cuda_engine(f.read()) as engine, engine.create_execution_context() as context:

        # select engine profile
        selected_profile = -1
        num_binding_per_profile = engine.num_bindings // engine.num_optimization_profiles
        for idx in range(engine.num_optimization_profiles):
            profile_shape = engine.get_profile_shape(profile_index = idx, binding = idx * num_binding_per_profile)
            if profile_shape[0][1] <= args.batch_size and profile_shape[2][1] >= args.batch_size and profile_shape[0][0] <= max_seq_length and profile_shape[2][0] >= max_seq_length:
                selected_profile = idx
                break
        if selected_profile == -1:
            raise RuntimeError("Could not find any profile that can run batch size {}.".format(args.batch_size))

        context.active_optimization_profile = selected_profile
        binding_idx_offset = selected_profile * num_binding_per_profile
        # Specify input shapes. These must be within the min/max bounds of the active profile 
        # Note that input shapes can be specified on a per-inference basis, but in this case, we only have a single shape.

        input_shape = (max_seq_length, args.batch_size)
        input_nbytes = trt.volume(input_shape) * trt.int32.itemsize
        for binding in range(3):
            context.set_binding_shape(binding_idx_offset + binding, input_shape)
        assert context.all_binding_shapes_specified

        # Create a stream in which to copy inputs/outputs and run inference.
        stream = cuda.Stream()

        # Allocate device memory for inputs.
        d_inputs = [cuda.mem_alloc(input_nbytes) for binding in range(3)]

        # Allocate output buffer by querying the size from the context. This may be different for different input shapes.
        h_output_ner = cuda.pagelocked_empty(tuple(context.get_binding_shape(binding_idx_offset + 3)), dtype=np.float32)
        d_output_ner = cuda.mem_alloc(h_output_ner.nbytes)

        h_output_intention = cuda.pagelocked_empty(tuple(context.get_binding_shape(binding_idx_offset + 4)), dtype=np.float32)
        d_output_intention = cuda.mem_alloc(h_output_intention.nbytes)

        def inference(feature):
            global h_output
            global h_output_2

            # Copy inputs
            input_ids_batch = np.dstack([feature.input_ids] * args.batch_size).squeeze()
            segment_ids_batch = np.dstack([feature.segment_ids] * args.batch_size).squeeze()
            input_mask_batch = np.dstack([feature.input_mask] * args.batch_size).squeeze()

            input_ids = cuda.register_host_memory(np.ascontiguousarray(input_ids_batch.ravel()))
            segment_ids = cuda.register_host_memory(np.ascontiguousarray(segment_ids_batch.ravel()))
            input_mask = cuda.register_host_memory(np.ascontiguousarray(input_mask_batch.ravel()))

            cuda.memcpy_htod_async(d_inputs[0], input_ids, stream)
            cuda.memcpy_htod_async(d_inputs[1], segment_ids, stream)
            cuda.memcpy_htod_async(d_inputs[2], input_mask, stream)

            # Run inference
            context.execute_async_v2(bindings=[0 for i in range(binding_idx_offset)] + [int(d_inp) for d_inp in d_inputs] + [int(d_output_ner), int(d_output_intention)], stream_handle=stream.handle)
            # Synchronize the stream
            stream.synchronize()

            # Transfer predictions back from GPU
            cuda.memcpy_dtoh_async(h_output_ner, d_output_ner, stream)
            cuda.memcpy_dtoh_async(h_output_intention, d_output_intention, stream)
            stream.synchronize()

            # Only retrieve and post-process the first batch
            # print('host outputs:', h_output_ner.shape, h_output_intention.shape)
            batch_ner = h_output_ner[0]
            print('batch_ner shape:', batch_ner.shape)
            batch_intention = h_output_intention[0]
            print('batch_intention shape:', batch_intention.shape)

            batch_ner = np.array(batch_ner.squeeze())
            batch_intention = np.array(batch_intention.squeeze())

            return batch_ner, batch_intention


        print("Question: {}".format(query))
        path = '/opt/tiger/startbash/models/fine-tuned/bert_checkpoint_choose2buy_d1113'
        ner_label_num, nerlabel2id, nerid2label, class_label_num, classlabel2id, classid2label = dp.init_predict_var(path)

        s = time.time()
        feature = question_features(query)[0]
        loop = 1000

        # check TensorRT model speed exclude preprocess and postprocess
        for i in range(loop):
            print(i)
            batch_ner, batch_intention = inference(feature)

            # query_length = len(query)
            # ner_res, intention_res = dp.get_predictions(batch_ner, batch_intention, query_length, 
            #                                             ner_label_num, nerlabel2id, nerid2label, 
            #                                             class_label_num, classlabel2id, classid2label)
            # print(ner_res, intention_res)

        e = time.time()
        print('avg time:', (e-s)/loop)
