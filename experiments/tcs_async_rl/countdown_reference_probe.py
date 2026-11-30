"""Compare fixed-prefix next tokens with an independent Transformers forward."""

import gc
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
from types import MethodType

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_inference_profiles import COUNTDOWN_COMMON_PROFILE


def fp32_projection(head, hidden):
    import torch.nn.functional as F

    bias = head.bias.float() if head.bias is not None else None
    return F.linear(hidden.float(), head.weight.float(), bias)


def loading_metadata_default(value):
    """Preserve Transformers' key sets as deterministic JSON arrays."""
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f'Unsupported loading metadata type: {type(value).__name__}')


def reference_forward(path, cases):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(path), dtype=torch.bfloat16, attn_implementation='eager',
        local_files_only=True, use_kernels=False, output_loading_info=True)
    if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise ValueError('Independent reference did not load every checkpoint parameter')
    model = model.to('cuda').eval()
    model.get_output_embeddings().forward = MethodType(fp32_projection, model.get_output_embeddings())
    vectors, details = {}, []
    with torch.inference_mode():
        for case in cases:
            ids = torch.tensor([case['input_ids']], device='cuda')
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite independent reference logits')
            lp = logits.log_softmax(-1).cpu()
            scores, tokens = lp.topk(5)
            vectors[case['case_id']] = lp
            details.append({'case_id': case['case_id'], 'top_token_ids': tokens.tolist(),
                            'top_logprobs': scores.tolist(), 'prefix_tokens': len(case['input_ids']),
                            'old_next_tokens': case['old_next_tokens'],
                            'old_next_logprobs': [float(lp[token]) for token in case['old_next_tokens']]})
    del model, logits, ids
    gc.collect()
    torch.cuda.empty_cache()
    return vectors, details, loading


def engine_forward(path, cases, vectors, probe):
    import sglang

    arguments = {key.removeprefix('sglang_'): value for key, value in COUNTDOWN_COMMON_PROFILE.items()}
    engine = sglang.Engine(model_path=str(path), dtype='bfloat16', context_length=32768,
                           max_running_requests=8, mem_fraction_static=.55, **arguments)
    results = []
    try:
        actual = {key: getattr(engine.server_args, key) for key in arguments}
        if actual != arguments:
            raise ValueError('Independent probe engine changed the declared common runtime')
        for case in cases:
            lp = vectors[case['case_id']]
            for batch in probe['request_batch_sizes']:
                for repeat in range(probe['repeats']):
                    output = engine.generate(
                        input_ids=[case['input_ids']]*batch,
                        sampling_params={'temperature': 1., 'top_k': 1, 'top_p': 1.,
                                         'max_new_tokens': 1, 'skip_special_tokens': False},
                        return_logprob=True, top_logprobs_num=5)
                    for replica, row in enumerate(output):
                        chosen = row['meta_info']['output_token_logprobs'][0]
                        results.append({'case_id': case['case_id'], 'request_batch_size': batch, 'repeat': repeat,
                                        'replica': replica, 'selected_token': chosen[1],
                                        'engine_logprob': chosen[0], 'reference_logprob': float(lp[chosen[1]]),
                                        'reference_top1_gap': float(lp.max()-lp[chosen[1]]),
                                        'engine_top_logprobs': row['meta_info']['output_top_logprobs']})
    finally:
        engine.shutdown()
    return actual, results


def run_gpu(cli, config):
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise ValueError('Independent prefix diagnostic requires one allocated ROCm GPU')
    if os.readlink('/proc/self/ns/pid') == os.environ.get('TCS_HOST_PID_NAMESPACE'):
        raise ValueError('Diagnostic requires the allocation private PID namespace')
    multiprocessing.set_start_method('spawn', force=True)
    prefixes = cli.run_dir/'prefixes.json'
    if file_sha256(prefixes) != config['inference_reference_probe']['prefixes_sha256']:
        raise ValueError('Independent diagnostic prefixes changed')
    cases = json.loads(prefixes.read_text())['cases']
    from experiments.tcs_async_rl.gsm8k_control import resolved_args

    path = Path(resolved_args(config, arm=cli.arm, work_dir=cli.work_dir,
                              run_dir=cli.run_dir, run_id='reference-probe')['hf_checkpoint'])
    vectors, reference, loading = reference_forward(path, cases)
    write_json(cli.run_dir/'reference-forward.json', {'cases': reference, 'finite': True,
               'implementation': 'Transformers eager attention, no cache, use_kernels=False, FP32 projection',
               'loading': loading,
               'versions': {k: importlib.metadata.version(k) for k in ('torch', 'transformers')}},
               default=loading_metadata_default)
    actual, engine = engine_forward(path, cases, vectors, config['inference_reference_probe'])
    write_json(cli.run_dir/'reference-results.json', {'reference': reference, 'engine': engine,
               'actual_engine_profile': actual, 'prefixes_sha256': file_sha256(prefixes),
               'accuracy_estimate': False, 'exact_output_agreement_required': False,
               'engine_computational_batches': 'Chosen internally by the scheduler. Request batch sizes are not a claim about computational batch sizes.'})
    write_json(cli.run_dir/'control-complete.json', {'completed': True, 'evaluation_only': True,
               'optimizer_updates': 0, 'uninformative': False, 'reference_probe': True})
